/**
 * @file main.cpp
 * @brief NGS UNet/CNN pipeline entry point. See ngs_unet/README.md for the full workflow.
 */
#include "unet.h"

#include "argparse/argparse.hpp"
#include "logger.h"
#include "rpp_runtime.h"
#include "rpp_drv_api.h"
#include "utils.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

// Default assets are bundled inside this demo so it can run without reading the Python NGS folder.
const char* DEFAULT_UNET_MODEL_PATH = "models/unet_cluster.onnx";
const char* DEFAULT_CNN_MODEL_PATH = "models/base_cnn.onnx";
const char* DEFAULT_IMAGE_DIR = "sequencing_pipeline";
const char* DEFAULT_OUTPUT_DIR = "final_demo_result";

// NGS demo defaults: process 100 sequencing cycles and keep small DNA clusters.
const int DEFAULT_START_CYCLE = 0;
const int DEFAULT_CYCLE_COUNT = 100;
const float DEFAULT_THRESHOLD = 0.5F;
const int DEFAULT_MIN_AREA = 3;

// Four fluorescence channels are loaded in the same order expected by the trained models.
const std::vector<std::string> CHANNEL_SUFFIXES = {"chA", "chC", "chG", "chT"};
// CNN output order matches train_cnn.py: BASES = ["A", "C", "G", "T"].
const std::vector<std::string> BASE_LABELS = {"A", "C", "G", "T"};
// Overlay colors make base calls visible at a glance in the rendered cycle image.
const std::vector<cv::Scalar> BASE_COLORS = {
    cv::Scalar(0, 255, 0),     // A: green
    cv::Scalar(255, 255, 0),   // C: cyan
    cv::Scalar(0, 255, 255),   // G: yellow
    cv::Scalar(255, 0, 255),   // T: magenta
};

// Connected-component output used by the base-calling stage.
struct Cluster {
    int x;
    int y;
    int area;
};

// Final per-cluster call: component location plus the CNN base class and score.
struct BaseCall {
    Cluster cluster;
    int base_index;
    float score;
};

// Per-cycle model-only timing; excludes image load, thresholding, connected components, drawing, and file writes.
struct InferenceTiming {
    float cluster_ms;
    float cnn_ms;
    float total_ms;
};

// Cycle-level result collected by worker threads and written in cycle order after the run.
struct CycleResult {
    bool processed{false};
    int cycle{-1};
    int worker_index{-1};
    int device_id{-1};
    size_t cluster_count{0};
    size_t call_count{0};
    std::string sequence;
    std::string centers;
    InferenceTiming timing{0.0F, 0.0F, 0.0F};
    double wall_latency_ms{0.0};
};

// Per-worker runtime summary used for the final multi-card dashboard.
struct DevicePerformance {
    int worker_index{-1};
    int device_id{-1};
    size_t cycles{0};
    size_t channel_images{0};
    size_t base_calls{0};
    double elapsed_sec{0.0};
    double throughput_cps{0.0};
    double average_wall_latency_ms{0.0};
    double average_unet_ms{0.0};
    double average_cnn_sum_ms{0.0};
    double average_cnn_patch_ms{0.0};
    double average_model_ms{0.0};
};

// First successfully initialized worker reports the model dimensions for the main thread.
struct ModelDimensionsSummary {
    bool available{false};
    std::string unet_input;
    std::string unet_output;
    std::string cnn_input;
    std::string cnn_output;
};

/**
 * @brief Format an RPP tensor shape for logging.
 * @param dims RPP tensor dimensions returned by the model binding.
 * @return Shape string such as "[4, 128, 128]".
 */
std::string dims_to_string(const infer1::Dims& dims)
{
    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << dims.d[i];
    }
    oss << "]";
    return oss.str();
}

/**
 * @brief Convert a cycle index to the three-digit filename token used by the dataset.
 * @param cycle Numeric sequencing cycle index.
 * @return Zero-padded cycle id, for example "000".
 */
std::string format_cycle(int cycle)
{
    std::ostringstream oss;
    oss << std::setw(3) << std::setfill('0') << cycle;
    return oss.str();
}

/**
 * @brief Trim leading and trailing whitespace from a string copy.
 * @param s Source string that may contain surrounding whitespace.
 * @return Trimmed copy of the input string.
 */
std::string trim_copy(const std::string& s)
{
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

/**
 * @brief Parse a comma-separated list of RPP device ids.
 * @param s Raw device list string, for example "0,1,3".
 * @return Parsed device ids in the order requested by the user.
 */
std::vector<int> parse_device_list(const std::string& s)
{
    std::vector<int> out;
    if (trim_copy(s).empty()) {
        return out;
    }

    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim_copy(item);
        if (item.empty()) {
            continue;
        }
        try {
            size_t pos = 0;
            const long long value = std::stoll(item, &pos, 10);
            if (pos != item.size() ||
                value < std::numeric_limits<int>::min() ||
                value > std::numeric_limits<int>::max()) {
                throw std::invalid_argument("bad device id");
            }
            out.push_back(static_cast<int>(value));
        } catch (const std::exception&) {
            throw std::runtime_error("invalid integer in --device-list: " + item);
        }
    }
    return out;
}

/**
 * @brief Query how many RPP devices are visible to the current process.
 * @return Available RPP card count, or 0 when the runtime query fails.
 */
int get_available_device_count()
{
    int device_count = 0;
    const rtError_t status = rtGetDeviceCount(&device_count);
    if (status != rtSuccess) {
        return 0;
    }
    return device_count;
}

/**
 * @brief Join integer values into a delimited string for logs.
 * @param values Integer list.
 * @param delimiter Separator between adjacent values.
 * @return Joined string.
 */
std::string join_ints(const std::vector<int>& values, const std::string& delimiter = ",")
{
    std::ostringstream oss;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            oss << delimiter;
        }
        oss << values[i];
    }
    return oss.str();
}

/**
 * @brief Convert cycle count to the number of loaded channel image files.
 * @param cycles Number of sequencing cycles.
 * @return Number of A/C/G/T channel images represented by those cycles.
 */
size_t channel_image_count(size_t cycles)
{
    return cycles * CHANNEL_SUFFIXES.size();
}

/**
 * @brief Build a readable prefix for worker/device status messages.
 * @param worker_index Logical worker index.
 * @param rt_device Physical RPP device id.
 * @return Prefix such as [worker 00 | device 01].
 */
std::string worker_prefix(int worker_index, int rt_device)
{
    std::ostringstream oss;
    oss << "[worker " << std::setw(2) << std::setfill('0') << worker_index
        << " | device " << std::setw(2) << std::setfill('0') << rt_device << "]";
    return oss.str();
}

/**
 * @brief Evenly distribute cycle request indices across worker threads.
 * @param total_requests Number of cycles to process.
 * @param worker_count Number of active workers.
 * @return Per-worker request index lists using round-robin assignment.
 */
std::vector<std::vector<size_t>> build_balanced_dispatch_plan(size_t total_requests, size_t worker_count)
{
    std::vector<std::vector<size_t>> assignments(worker_count);
    if (worker_count == 0) {
        return assignments;
    }

    for (size_t request_index = 0; request_index < total_requests; ++request_index) {
        assignments[request_index % worker_count].push_back(request_index);
    }
    return assignments;
}

/**
 * @brief Check whether any channel image exists for a sequencing cycle.
 * @param cycle Sequencing cycle index.
 * @param image_dir Directory containing channel image files.
 * @return True when at least one A/C/G/T image file exists.
 */
bool cycle_has_any_channel(int cycle, const std::filesystem::path& image_dir)
{
    const std::string cycle_id = format_cycle(cycle);
    for (const auto& suffix : CHANNEL_SUFFIXES) {
        const auto image_path = image_dir / ("img_" + cycle_id + "_" + suffix + ".png");
        if (std::filesystem::exists(image_path)) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Collect the contiguous cycle range that exists on disk, preserving the old stop-on-missing behavior.
 * @param start_cycle First requested cycle.
 * @param cycle_count Requested number of cycles.
 * @param image_dir Directory containing channel image files.
 * @param first_missing_cycle Output first missing cycle, or -1 when none are missing.
 * @return Cycle ids to schedule for worker threads.
 */
std::vector<int> collect_existing_cycles(int start_cycle,
                                         int cycle_count,
                                         const std::filesystem::path& image_dir,
                                         int& first_missing_cycle)
{
    std::vector<int> cycles;
    first_missing_cycle = -1;
    cycles.reserve(static_cast<size_t>(std::max(0, cycle_count)));

    for (int cycle = start_cycle; cycle < start_cycle + cycle_count; ++cycle) {
        if (!cycle_has_any_channel(cycle, image_dir)) {
            first_missing_cycle = cycle;
            break;
        }
        cycles.push_back(cycle);
    }
    return cycles;
}

/**
 * @brief Resolve a user path from the current build directory or nearby source directories.
 * @param requested_path User-provided or default path to an existing file or directory.
 * @return First existing candidate path, or the expanded path when no candidate exists.
 */
std::filesystem::path resolve_existing_path(const std::string& requested_path)
{
    if (requested_path.empty()) {
        return {};
    }

    std::filesystem::path path(expand_user_path(requested_path));
    if (std::filesystem::exists(path)) {
        return path;
    }
    if (path.is_absolute()) {
        return path;
    }

    // Demo runs usually start from ngs_unet/build, so try cwd and parent source paths.
    const auto current = std::filesystem::current_path();
    const std::vector<std::filesystem::path> candidates = {
        current / path,
        current.parent_path() / path,
        current.parent_path().parent_path() / path,
    };

    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate)) {
            return candidate;
        }
    }

    return path;
}

/**
 * @brief Load one sequencing cycle as four normalized channels and one NCHW tensor.
 * @param cycle Sequencing cycle index to load.
 * @param image_dir Directory containing img_XXX_chA/chC/chG/chT.png files.
 * @param width Model input width in pixels.
 * @param height Model input height in pixels.
 * @param channels Output normalized OpenCV channel images in A/C/G/T channel order.
 * @param nchw_tensor Output float tensor laid out as [4, height, width].
 * @return True when at least one channel image exists for the cycle.
 */
bool load_4_channels(int cycle,
                     const std::filesystem::path& image_dir,
                     int width,
                     int height,
                     std::vector<cv::Mat>& channels,
                     std::vector<float>& nchw_tensor)
{
    channels.clear();
    nchw_tensor.assign(CHANNEL_SUFFIXES.size() * static_cast<size_t>(height) * static_cast<size_t>(width), 0.0F);

    bool any_channel_loaded = false;
    const std::string cycle_id = format_cycle(cycle);

    for (size_t c = 0; c < CHANNEL_SUFFIXES.size(); ++c) {
        // Build the channel filename used by the generated sequencing dataset.
        const auto image_path = image_dir / ("img_" + cycle_id + "_" + CHANNEL_SUFFIXES[c] + ".png");
        cv::Mat gray = cv::imread(image_path.string(), cv::IMREAD_GRAYSCALE);

        // Missing channel files become zeros, matching the Python demo fallback behavior.
        if (gray.empty()) {
            gray = cv::Mat::zeros(height, width, CV_8UC1);
        } else {
            any_channel_loaded = true;
            cv::resize(gray, gray, cv::Size(width, height));
        }

        cv::Mat float_channel;
        gray.convertTo(float_channel, CV_32FC1, 1.0 / 255.0);
        if (!float_channel.isContinuous()) {
            // Keep the backing data contiguous before copying it into the RPP input tensor.
            float_channel = float_channel.clone();
        }

        // Pack the model input as NCHW planes: A plane, C plane, G plane, T plane.
        const size_t plane_size = static_cast<size_t>(height) * static_cast<size_t>(width);
        std::copy(float_channel.ptr<float>(),
                  float_channel.ptr<float>() + plane_size,
                  nchw_tensor.begin() + static_cast<std::ptrdiff_t>(c * plane_size));
        channels.push_back(float_channel);
    }

    return any_channel_loaded;
}

/**
 * @brief Build a grayscale background image by averaging the four fluorescence channels.
 * @param channels Normalized A/C/G/T channel images.
 * @return 8-bit grayscale image used as the overlay background.
 */
cv::Mat average_channel_image(const std::vector<cv::Mat>& channels)
{
    // Average normalized channels so weak signals from every base remain visible.
    cv::Mat mean = cv::Mat::zeros(channels[0].size(), CV_32FC1);
    for (const auto& channel : channels) {
        mean += channel;
    }
    mean /= static_cast<float>(channels.size());

    cv::Mat gray;
    mean.convertTo(gray, CV_8UC1, 255.0);
    return gray;
}

/**
 * @brief Convert the UNet probability plane into a binary cluster mask.
 * @param output_data Flattened UNet output from RPP inference.
 * @param output_width UNet output width in pixels.
 * @param output_height UNet output height in pixels.
 * @param threshold Probability threshold used to mark cluster pixels.
 * @return 8-bit mask with 1 for detected cluster pixels and 0 for background.
 */
cv::Mat threshold_unet_output(const std::vector<float>& output_data,
                              int output_width,
                              int output_height,
                              float threshold)
{
    const size_t plane_size = static_cast<size_t>(output_width) * static_cast<size_t>(output_height);
    if (output_data.size() < plane_size) {
        return {};
    }

    // Threshold the first output plane into the binary mask used by connected components.
    cv::Mat mask(output_height, output_width, CV_8UC1);
    for (int y = 0; y < output_height; ++y) {
        auto* row = mask.ptr<unsigned char>(y);
        const size_t row_offset = static_cast<size_t>(y) * static_cast<size_t>(output_width);
        for (int x = 0; x < output_width; ++x) {
            row[x] = output_data[row_offset + static_cast<size_t>(x)] > threshold ? 1U : 0U;
        }
    }

    return mask;
}

/**
 * @brief Find DNA cluster centers from the thresholded UNet mask.
 * @param mask Binary UNet mask with non-zero pixels marking candidate clusters.
 * @param min_area Minimum connected-component area to keep.
 * @return Cluster centers and areas in pixel coordinates.
 */
std::vector<Cluster> get_cluster_centers(const cv::Mat& mask, int min_area)
{
    std::vector<Cluster> clusters;
    if (mask.empty()) {
        return clusters;
    }

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    // OpenCV connected components converts the segmentation mask into cluster candidates.
    const int num_labels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 4);

    // Label 0 is background; each remaining label is a candidate DNA cluster.
    for (int i = 1; i < num_labels; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < min_area) {
            continue;
        }
        const int cx = static_cast<int>(centroids.at<double>(i, 0));
        const int cy = static_cast<int>(centroids.at<double>(i, 1));
        clusters.push_back({cx, cy, area});
    }

    return clusters;
}

/**
 * @brief Extract a four-channel patch around one cluster and pack it for CNN inference.
 * @param channels Normalized A/C/G/T channel images.
 * @param center_x Cluster center x coordinate in pixels.
 * @param center_y Cluster center y coordinate in pixels.
 * @param patch_width CNN input patch width in pixels.
 * @param patch_height CNN input patch height in pixels.
 * @param nchw_tensor Output float tensor laid out as [4, patch_height, patch_width].
 * @return True when the requested patch is fully inside the image.
 */
bool build_patch_tensor(const std::vector<cv::Mat>& channels,
                        int center_x,
                        int center_y,
                        int patch_width,
                        int patch_height,
                        std::vector<float>& nchw_tensor)
{
    if (channels.size() != CHANNEL_SUFFIXES.size() || patch_width <= 0 || patch_height <= 0) {
        return false;
    }

    const int image_width = channels[0].cols;
    const int image_height = channels[0].rows;
    // Match the Python CNN demo: crop a 24x24 window centered on the cluster when possible.
    const int x1 = std::max(0, center_x - patch_width / 2);
    const int y1 = std::max(0, center_y - patch_height / 2);
    const int x2 = x1 + patch_width;
    const int y2 = y1 + patch_height;
    if (x2 > image_width || y2 > image_height) {
        return false;
    }

    const size_t plane_size = static_cast<size_t>(patch_width) * static_cast<size_t>(patch_height);
    nchw_tensor.assign(channels.size() * plane_size, 0.0F);
    const cv::Rect roi(x1, y1, patch_width, patch_height);

    // Copy each channel patch into its own NCHW plane for the CNN model.
    for (size_t c = 0; c < channels.size(); ++c) {
        const cv::Mat patch = channels[c](roi);
        for (int y = 0; y < patch_height; ++y) {
            const float* row = patch.ptr<float>(y);
            const size_t dst_offset = c * plane_size + static_cast<size_t>(y) * static_cast<size_t>(patch_width);
            std::copy(row,
                      row + patch_width,
                      nchw_tensor.begin() + static_cast<std::ptrdiff_t>(dst_offset));
        }
    }

    return true;
}

/**
 * @brief Run the CNN base caller for a single cluster.
 * @param cluster Cluster center selected from the UNet mask.
 * @param channels Normalized A/C/G/T cycle images.
 * @param cnn RPP-backed CNN model wrapper.
 * @param inference_count Number of timed execute calls used for averaging.
 * @param score Output best class score from the CNN logits.
 * @param inference_ms Output CNN model inference time for this cluster patch.
 * @return Base index in A/C/G/T order, or -1 when the cluster cannot be called.
 */
int predict_base(const Cluster& cluster,
                 const std::vector<cv::Mat>& channels,
                 Unet& cnn,
                 int inference_count,
                 float& score,
                 float& inference_ms)
{
    inference_ms = 0.0F;

    std::vector<float> patch_tensor;
    // Crop and pack the local cluster patch before handing it to the CNN.
    if (!build_patch_tensor(channels,
                            cluster.x,
                            cluster.y,
                            cnn.getInputWidth(),
                            cnn.getInputHeight(),
                            patch_tensor)) {
        return -1;
    }

    std::vector<float> output_data;
    float average_ms = 0.0F;
    // RPP CNN inference returns four logits in A/C/G/T order. average_ms is averaged over --loop executes.
    if (!cnn.infer(patch_tensor, inference_count, output_data, average_ms)) {
        return -1;
    }
    inference_ms = average_ms;
    if (output_data.size() < BASE_LABELS.size()) {
        return -1;
    }

    int best_index = -1;
    score = -std::numeric_limits<float>::infinity();
    // Argmax selects the most likely DNA base for this cluster.
    for (size_t i = 0; i < BASE_LABELS.size(); ++i) {
        if (output_data[i] > score) {
            score = output_data[i];
            best_index = static_cast<int>(i);
        }
    }

    return best_index;
}

/**
 * @brief Run CNN base calling for every UNet cluster that has a valid patch.
 * @param clusters DNA cluster centers from the UNet mask.
 * @param channels Normalized A/C/G/T cycle images.
 * @param cnn RPP-backed CNN model wrapper.
 * @param inference_count Number of timed execute calls used for averaging.
 * @param cnn_inference_ms Output sum of CNN model inference time across all valid cluster patches.
 * @return Base calls for clusters that were successfully classified.
 */
std::vector<BaseCall> call_cluster_bases(const std::vector<Cluster>& clusters,
                                         const std::vector<cv::Mat>& channels,
                                         Unet& cnn,
                                         int inference_count,
                                         float& cnn_inference_ms)
{
    std::vector<BaseCall> calls;
    calls.reserve(clusters.size());
    cnn_inference_ms = 0.0F;

    // Each cluster is classified independently using the same CNN engine.
    for (const auto& cluster : clusters) {
        float score = 0.0F;
        float patch_inference_ms = 0.0F;
        const int base_index = predict_base(cluster, channels, cnn, inference_count, score, patch_inference_ms);
        if (base_index < 0) {
            continue;
        }
        cnn_inference_ms += patch_inference_ms;
        calls.push_back({cluster, base_index, score});
    }

    return calls;
}

/**
 * @brief Build per-cycle model-only timing from the UNet and CNN inference measurements.
 * @param cluster_ms UNet cluster model inference time in milliseconds.
 * @param cnn_ms Sum of CNN base-calling model inference times in milliseconds.
 * @return Cluster, CNN, and combined inference times.
 */
InferenceTiming make_inference_timing(float cluster_ms, float cnn_ms)
{
    return {cluster_ms, cnn_ms, cluster_ms + cnn_ms};
}

/**
 * @brief Convert a CNN class index to a DNA base label.
 * @param base_index CNN output class index.
 * @return "A", "C", "G", "T", or "N" for an invalid index.
 */
std::string base_label(int base_index)
{
    if (base_index >= 0 && base_index < static_cast<int>(BASE_LABELS.size())) {
        return BASE_LABELS[static_cast<size_t>(base_index)];
    }
    return "N";
}

/**
 * @brief Concatenate per-cluster base labels into the per-cycle sequence string.
 * @param calls Base calls generated for one sequencing cycle.
 * @return Sequence string in cluster iteration order.
 */
std::string called_sequence(const std::vector<BaseCall>& calls)
{
    std::string sequence;
    sequence.reserve(calls.size());
    // Preserve connected-component order so text output matches the overlay call order.
    for (const auto& call : calls) {
        sequence += base_label(call.base_index);
    }
    return sequence;
}

/**
 * @brief Format per-cluster center/base/score tuples for clusters_result.txt.
 * @param calls Base calls generated for one sequencing cycle.
 * @return Semicolon-separated tuple list.
 */
std::string format_call_centers(const std::vector<BaseCall>& calls)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) {
            oss << ";";
        }
        oss << "(" << calls[i].cluster.x
            << "," << calls[i].cluster.y
            << "," << base_label(calls[i].base_index)
            << "," << calls[i].score
            << ")";
    }
    return oss.str();
}

/**
 * @brief Save the binary mask and an overlay that colors A/C/G/T calls differently.
 * @param cycle Sequencing cycle index used in output filenames.
 * @param output_dir Directory for generated PNG outputs.
 * @param channels Normalized A/C/G/T cycle images.
 * @param mask Binary UNet mask.
 * @param calls Base calls to render on the overlay.
 * @return True when both PNG files are written successfully.
 */
bool save_inference_images(int cycle,
                           const std::filesystem::path& output_dir,
                           const std::vector<cv::Mat>& channels,
                           const cv::Mat& mask,
                           const std::vector<BaseCall>& calls)
{
    // Ensure the result directory exists before writing per-cycle artifacts.
    std::filesystem::create_directories(output_dir);

    cv::Mat display_mask = mask;
    if (display_mask.size() != channels[0].size()) {
        // Keep the mask aligned with the original display size if model output differs.
        cv::resize(display_mask, display_mask, channels[0].size(), 0.0, 0.0, cv::INTER_NEAREST);
    }

    // Build the visual background and red segmentation overlay.
    cv::Mat gray = average_channel_image(channels);
    cv::Mat base_img;
    cv::cvtColor(gray, base_img, cv::COLOR_GRAY2BGR);

    cv::Mat red_mask = cv::Mat::zeros(base_img.size(), base_img.type());
    red_mask.setTo(cv::Scalar(0, 0, 255), display_mask > 0);

    cv::Mat overlay;
    cv::addWeighted(base_img, 0.7, red_mask, 0.3, 0.0, overlay);

    // Draw each called base with a stable base-specific color and text label.
    for (const auto& call : calls) {
        const cv::Scalar color = BASE_COLORS[static_cast<size_t>(call.base_index) % BASE_COLORS.size()];
        const cv::Point center(call.cluster.x, call.cluster.y);
        const std::string label = base_label(call.base_index);
        cv::circle(overlay, center, 4, color, -1);
        cv::putText(overlay,
                    label,
                    cv::Point(call.cluster.x + 5, call.cluster.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.38,
                    cv::Scalar(0, 0, 0),
                    2,
                    cv::LINE_AA);
        cv::putText(overlay,
                    label,
                    cv::Point(call.cluster.x + 5, call.cluster.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv::LINE_AA);
    }

    cv::Mat mask_u8;
    display_mask.convertTo(mask_u8, CV_8UC1, 255.0);

    // Keep output filenames compatible with the Python demo naming style.
    const std::string cycle_id = format_cycle(cycle);
    const auto mask_path = output_dir / ("cycle_" + cycle_id + "_mask.png");
    const auto overlay_path = output_dir / ("cycle_" + cycle_id + "_overlay.png");

    return cv::imwrite(mask_path.string(), mask_u8) && cv::imwrite(overlay_path.string(), overlay);
}

/**
 * @brief Convert an output directory argument to an absolute path.
 * @param requested_path User-provided or default output directory path.
 * @return Absolute output directory path.
 */
std::filesystem::path resolve_output_path(const std::string& requested_path)
{
    std::filesystem::path path(expand_user_path(requested_path));
    if (path.is_absolute()) {
        return path;
    }
    return std::filesystem::current_path() / path;
}

/**
 * @brief Format a floating-point value using a fixed number of decimal places.
 * @param value Numeric value to format.
 * @param precision Number of decimal places to keep.
 * @return Fixed-point string representation.
 */
std::string format_decimal(double value, int precision = 3)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

/**
 * @brief Build a compact ASCII utilization bar for the per-device dashboard.
 * @param ratio Relative throughput ratio in the range [0, 1].
 * @param width Character width of the generated bar.
 * @return ASCII bar string.
 */
std::string make_bar(double ratio, size_t width = 24)
{
    ratio = std::clamp(ratio, 0.0, 1.0);
    const size_t filled = static_cast<size_t>(ratio * static_cast<double>(width) + 0.5);
    return "[" + std::string(filled, '=') + std::string(width - filled, '.') + "]";
}

/**
 * @brief Clear the current terminal line before printing a live progress update or worker status.
 * @param width Number of spaces used to overwrite the current terminal line.
 */
void clear_console_line(size_t width = 140)
{
    std::cout << '\r' << std::string(width, ' ') << '\r';
}

/**
 * @brief Build the live single-line progress text shown while worker threads are running.
 * @param completed Number of completed cycle requests.
 * @param total Total scheduled cycle requests.
 * @param inference_count Timed execute loop count used by each model call.
 * @param start_time Wall-clock timestamp when inference work started.
 * @param final True when rendering the last progress line for the run.
 * @return Formatted progress line.
 */
std::string make_progress_line(size_t completed,
                               size_t total,
                               int inference_count,
                               const std::chrono::steady_clock::time_point& start_time,
                               bool final)
{
    completed = std::min(completed, total);
    const double ratio = (total > 0) ? (static_cast<double>(completed) / static_cast<double>(total)) : 1.0;
    const double percent = ratio * 100.0;
    const double elapsed_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    const double throughput_cps = (elapsed_sec > 0.0)
        ? (static_cast<double>(completed) / elapsed_sec)
        : 0.0;
    const double eta_sec = (throughput_cps > 0.0 && completed < total)
        ? (static_cast<double>(total - completed) / throughput_cps)
        : 0.0;

    std::ostringstream oss;
    oss << "  progress " << make_bar(ratio, 16)
        << " " << completed << "/" << total << " cyc"
        << " | " << channel_image_count(completed) << "/" << channel_image_count(total) << " imgs"
        << " | " << format_decimal(percent, 1) << "%"
        << " | " << format_decimal(throughput_cps) << " cyc/s"
        << " | " << format_decimal(elapsed_sec, 1) << "s elapsed";
    if (completed < total) {
        oss << " | " << format_decimal(eta_sec, 1) << "s eta";
    } else {
        oss << " | done";
    }
    if (final && completed < total) {
        oss << " | stopped";
    }
    oss << " | loop=" << inference_count;
    return oss.str();
}

/**
 * @brief Refresh the live progress line. Caller holds the console mutex.
 * @param completed Number of completed cycle requests.
 * @param total Total scheduled cycle requests.
 * @param inference_count Timed execute loop count used by each model call.
 * @param start_time Wall-clock timestamp when inference work started.
 * @param final True when the line should be terminated with a newline.
 */
void print_progress_line(size_t completed,
                         size_t total,
                         int inference_count,
                         const std::chrono::steady_clock::time_point& start_time,
                         bool final)
{
    clear_console_line();
    std::cout << make_progress_line(completed, total, inference_count, start_time, final);
    if (final) {
        std::cout << std::endl;
    } else {
        std::cout << std::flush;
    }
}

/**
 * @brief Refresh the worker initialization progress line. Caller holds the console mutex.
 * @param ready Number of workers that finished model initialization and warmup.
 * @param total Total active worker count.
 * @param start_time Wall-clock timestamp when worker initialization monitoring started.
 * @param final True when the line should be terminated with a newline.
 */
void print_initialization_line(size_t ready,
                               size_t total,
                               const std::chrono::steady_clock::time_point& start_time,
                               bool final)
{
    ready = std::min(ready, total);
    const double ratio = (total > 0) ? (static_cast<double>(ready) / static_cast<double>(total)) : 1.0;
    const double elapsed_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();

    clear_console_line();
    std::cout << "  init     " << make_bar(ratio, 16)
              << " " << ready << "/" << total << " workers"
              << " | loading UNet/CNN engines + warmup"
              << " | " << format_decimal(elapsed_sec, 1) << "s elapsed";
    if (final) {
        std::cout << (ready == total ? " | ready" : " | stopped") << std::endl;
    } else {
        std::cout << std::flush;
    }
}

/**
 * @brief Print a horizontal separator line in the terminal dashboard.
 * @param ch Character used to build the separator line.
 * @param width Width of the separator line in characters.
 */
void print_rule(char ch = '=', size_t width = 78)
{
    std::cout << std::string(width, ch) << std::endl;
}

/**
 * @brief Print one titled dashboard section with an optional subtitle.
 * @param title Primary section title.
 * @param subtitle Optional one-line description shown below the title.
 */
void print_section_title(const std::string& title, const std::string& subtitle = std::string())
{
    print_rule('=');
    std::cout << title << std::endl;
    if (!subtitle.empty()) {
        std::cout << subtitle << std::endl;
    }
    print_rule('-');
}

/**
 * @brief Print one aligned key/value row in the run configuration panel.
 * @param label Left-hand label text.
 * @param value Right-hand value text.
 * @param label_width Alignment width used for the label column.
 */
void print_key_value_row(const std::string& label, const std::string& value, size_t label_width = 18)
{
    const auto old_flags = std::cout.flags();
    std::cout << "  " << std::left << std::setw(static_cast<int>(label_width)) << label
              << " : " << value << std::endl;
    std::cout.flags(old_flags);
}

/**
 * @brief Print one highlighted metric row in the performance dashboard.
 * @param label Metric label shown in brackets.
 * @param value Metric value.
 * @param detail Optional explanatory detail.
 */
void print_metric_row(const std::string& label, const std::string& value, const std::string& detail = std::string())
{
    const auto old_flags = std::cout.flags();
    std::cout << "  " << std::left << std::setw(16) << ("[" + label + "]")
              << " " << value;
    if (!detail.empty()) {
        std::cout << "   " << detail;
    }
    std::cout << std::endl;
    std::cout.flags(old_flags);
}

/**
 * @brief Print the top-level run configuration before workers begin processing cycles.
 * @param unet_model_path Resolved UNet model file.
 * @param cnn_model_path Resolved CNN model file.
 * @param image_dir Resolved sequencing image directory.
 * @param output_dir Resolved output directory.
 * @param requested_cycle_count User-requested cycle count before missing-cycle truncation.
 * @param scheduled_cycle_count Cycle requests scheduled for inference.
 * @param inference_count Timed execute loop count used by each model wrapper.
 * @param device_ids Active device ids.
 * @param dims Model dimensions reported by the first initialized worker.
 */
void print_run_configuration(const std::filesystem::path& unet_model_path,
                             const std::filesystem::path& cnn_model_path,
                             const std::filesystem::path& image_dir,
                             const std::filesystem::path& output_dir,
                             int requested_cycle_count,
                             size_t scheduled_cycle_count,
                             int inference_count,
                             const std::vector<int>& device_ids,
                             const ModelDimensionsSummary& dims)
{
    const std::string tensor_layout =
        dims.available
            ? ("UNet " + dims.unet_input + " -> " + dims.unet_output +
               " | CNN " + dims.cnn_input + " -> " + dims.cnn_output)
            : "unknown";

    print_section_title(
        "XDL MULTI-CARD NGS UNET // RUN CONFIG",
        "NGS UNet/CNN inference across multiple devices with structured result capture");
    print_key_value_row("UNet Model", unet_model_path.string());
    print_key_value_row("CNN Model", cnn_model_path.string());
    print_key_value_row("Image Root", image_dir.string());
    print_key_value_row("Tensor Layout", tensor_layout);
    print_key_value_row(
        "Workload",
        std::to_string(requested_cycle_count) + " requested / " +
            std::to_string(scheduled_cycle_count) + " prepared / " +
            std::to_string(scheduled_cycle_count) + " cycle requests / " +
            std::to_string(channel_image_count(scheduled_cycle_count)) + " channel images");
    print_key_value_row("Loop Count", std::to_string(inference_count) + " timed executes per model call");
    print_key_value_row(
        "Devices",
        join_ints(device_ids) + " (" + std::to_string(device_ids.size()) + " active)");
    print_key_value_row("Dispatch", "balanced round-robin");
    print_key_value_row("Result Directory", output_dir.string());
    print_rule('=');
}

/**
 * @brief Write ordered text outputs after all worker threads finish.
 * @param output_dir Directory for text result files.
 * @param results Cycle results in request/cycle order.
 * @param device_performance Per-worker performance summary.
 * @param wall_clock_ms Total multi-card wall-clock time in milliseconds.
 * @param wall_clock_sec Total multi-card wall-clock time in seconds.
 * @param aggregate_cps Aggregate cycles per second.
 * @return True when all result files are written.
 */
bool write_result_files(const std::filesystem::path& output_dir,
                        const std::vector<CycleResult>& results,
                        const std::vector<DevicePerformance>& device_performance,
                        long long wall_clock_ms,
                        double wall_clock_sec,
                        double aggregate_cps)
{
    std::filesystem::create_directories(output_dir);

    std::ofstream clusters_file(output_dir / "clusters_result.txt");
    if (!clusters_file.is_open()) {
        std::cerr << "Failed to open clusters_result.txt in output directory." << std::endl;
        return false;
    }

    std::ofstream basecall_file(output_dir / "basecall_result.txt");
    if (!basecall_file.is_open()) {
        std::cerr << "Failed to open basecall_result.txt in output directory." << std::endl;
        return false;
    }

    std::ofstream performance_file(output_dir / "performance_result.txt");
    if (!performance_file.is_open()) {
        std::cerr << "Failed to open performance_result.txt in output directory." << std::endl;
        return false;
    }

    for (const auto& result : results) {
        const std::string cycle_id = format_cycle(result.cycle);
        clusters_file << "Cycle " << cycle_id
                      << " | worker=" << result.worker_index
                      << " | device=" << result.device_id
                      << " | clusters=" << result.cluster_count
                      << " | calls=" << result.call_count
                      << " | sequence=" << (result.sequence.empty() ? "none" : result.sequence)
                      << " | centers=" << result.centers
                      << "\n";

        basecall_file << "Cycle " << cycle_id
                      << " | " << (result.sequence.empty() ? "none" : result.sequence)
                      << " | worker=" << result.worker_index
                      << " | device=" << result.device_id
                      << "\n";

        performance_file << "Cycle " << cycle_id
                         << " | worker=" << result.worker_index
                         << " | device=" << result.device_id
                         << " | cluster_inference_ms=" << std::fixed << std::setprecision(3)
                         << result.timing.cluster_ms
                         << " | cnn_inference_ms=" << std::fixed << std::setprecision(3)
                         << result.timing.cnn_ms
                         << " | total_inference_ms=" << std::fixed << std::setprecision(3)
                         << result.timing.total_ms
                         << " | wall_latency_ms=" << std::fixed << std::setprecision(3)
                         << result.wall_latency_ms
                         << "\n";
    }

    performance_file << "Summary"
                     << " | wall_clock_ms=" << wall_clock_ms
                     << " | wall_clock_sec=" << std::fixed << std::setprecision(3) << wall_clock_sec
                     << " | aggregate_cycles_per_sec=" << std::fixed << std::setprecision(3) << aggregate_cps
                     << "\n";

    for (const auto& device : device_performance) {
        performance_file << "Device " << device.device_id
                         << " | worker=" << device.worker_index
                         << " | cycles=" << device.cycles
                         << " | channel_images=" << device.channel_images
                         << " | base_calls=" << device.base_calls
                         << " | elapsed_sec=" << std::fixed << std::setprecision(3) << device.elapsed_sec
                         << " | cycles_per_sec=" << std::fixed << std::setprecision(3) << device.throughput_cps
                         << " | avg_wall_latency_ms=" << std::fixed << std::setprecision(3)
                         << device.average_wall_latency_ms
                         << " | avg_unet_ms=" << std::fixed << std::setprecision(3)
                         << device.average_unet_ms
                         << " | avg_cnn_sum_ms=" << std::fixed << std::setprecision(3)
                         << device.average_cnn_sum_ms
                         << " | avg_cnn_patch_ms=" << std::fixed << std::setprecision(3)
                         << device.average_cnn_patch_ms
                         << " | avg_model_ms=" << std::fixed << std::setprecision(3)
                         << device.average_model_ms
                         << "\n";
    }

    return true;
}

/**
 * @brief Print aggregate and per-device performance once the multi-card run completes.
 * @param processed Number of completed cycles.
 * @param wall_clock_ms Total multi-card wall-clock time in milliseconds.
 * @param wall_clock_sec Total multi-card wall-clock time in seconds.
 * @param aggregate_cps Aggregate cycles per second.
 * @param device_performance Per-worker performance summary.
 */
void print_performance_summary(size_t processed,
                               long long wall_clock_ms,
                               double wall_clock_sec,
                               double aggregate_cps,
                               int inference_count,
                               size_t total_base_calls,
                               double average_wall_latency_ms,
                               double average_unet_ms,
                               double average_cnn_sum_ms,
                               double average_cnn_patch_ms,
                               double average_model_ms,
                               const std::vector<DevicePerformance>& device_performance)
{
    print_section_title(
        "PERFORMANCE DASHBOARD",
        "High-signal run summary with aggregate throughput, latency, and device-level distribution");

    print_metric_row(
        "THROUGHPUT",
        format_decimal(aggregate_cps) + " cyc/s",
        std::to_string(processed) + " completed cycles (" +
            std::to_string(channel_image_count(processed)) + " channel images) across " +
            std::to_string(device_performance.size()) + " devices");
    print_metric_row(
        "LOOP COUNT",
        std::to_string(inference_count),
        "timed executes per UNet call and per CNN patch call");
    print_metric_row(
        "LATENCY",
        format_decimal(average_wall_latency_ms) + " ms",
        "average per cycle request");
    print_metric_row(
        "UNET",
        format_decimal(average_unet_ms) + " ms",
        "average per UNet execute, measured with loop=" + std::to_string(inference_count));
    print_metric_row(
        "CNN/PATCH",
        format_decimal(average_cnn_patch_ms) + " ms",
        "average per CNN patch execute across " + std::to_string(total_base_calls) + " base calls");
    print_metric_row(
        "CNN/CYCLE",
        format_decimal(average_cnn_sum_ms) + " ms",
        "average sum of CNN patch execute averages per cycle");
    print_metric_row(
        "MODEL TIME",
        format_decimal(average_model_ms) + " ms",
        "average UNet + CNN inference time");
    print_metric_row(
        "WALL CLOCK",
        std::to_string(wall_clock_ms) + " ms",
        format_decimal(wall_clock_sec, 3) + " s end-to-end");

    std::cout << std::endl;
    std::cout << "DEVICE BREAKDOWN" << std::endl;
    std::cout << "  "
              << std::setw(4) << "card"
              << " " << std::setw(6) << "worker"
              << " " << std::setw(14) << "util"
              << " " << std::setw(4) << "cyc"
              << " " << std::setw(5) << "imgs"
              << " " << std::setw(6) << "calls"
              << " " << std::setw(7) << "cyc/s"
              << " " << std::setw(8) << "lat_ms"
              << " " << std::setw(7) << "unet"
              << " " << std::setw(9) << "cnn_patch"
              << " " << std::setw(7) << "cnn_cyc"
              << " " << std::setw(8) << "model"
              << " " << std::setw(9) << "elapsed_s"
              << std::endl;

    double max_throughput = 0.0;
    for (const auto& device : device_performance) {
        max_throughput = std::max(max_throughput, device.throughput_cps);
    }

    for (const auto& device : device_performance) {
        const double ratio = (max_throughput > 0.0) ? (device.throughput_cps / max_throughput) : 0.0;
        std::cout << "  "
                  << std::setw(4) << device.device_id
                  << " " << std::setw(6) << device.worker_index
                  << " " << std::setw(14) << make_bar(ratio, 12)
                  << " " << std::setw(4) << device.cycles
                  << " " << std::setw(5) << device.channel_images
                  << " " << std::setw(6) << device.base_calls
                  << " " << std::setw(7) << format_decimal(device.throughput_cps)
                  << " " << std::setw(8) << format_decimal(device.average_wall_latency_ms)
                  << " " << std::setw(7) << format_decimal(device.average_unet_ms)
                  << " " << std::setw(9) << format_decimal(device.average_cnn_patch_ms)
                  << " " << std::setw(7) << format_decimal(device.average_cnn_sum_ms)
                  << " " << std::setw(8) << format_decimal(device.average_model_ms)
                  << " " << std::setw(9) << format_decimal(device.elapsed_sec)
                  << std::endl;
    }
    print_rule('=');
}

} // namespace

/**
 * @brief Parse CLI options and run the full NGS UNet segmentation plus CNN base-calling workflow.
 * @param argc Command-line argument count.
 * @param argv Command-line argument vector.
 * @return EXIT_SUCCESS when at least one cycle is processed successfully.
 */
int main(int argc, char** argv)
{
    // CLI defaults point to assets copied into the ngs_unet demo folder.
    std::string unet_model_path_arg = DEFAULT_UNET_MODEL_PATH;
    std::string cnn_model_path_arg = DEFAULT_CNN_MODEL_PATH;
    std::string image_dir_arg = DEFAULT_IMAGE_DIR;
    std::string output_dir_arg = DEFAULT_OUTPUT_DIR;
    std::string device_list_arg;
    int start_cycle = DEFAULT_START_CYCLE;
    int cycle_count = DEFAULT_CYCLE_COUNT;
    int inference_count = 1;
    int min_area = DEFAULT_MIN_AREA;
    int requested_device_count = 0;
    float threshold = DEFAULT_THRESHOLD;
    bool verbose = false;

    // argparse collects model paths, dataset path, cycle range, and RPP logging controls.
    argparse::ArgumentParser program(
        "ngs_unet demo: multi-device NGS UNet/CNN inference with per-cycle reports",
        "0.2",
        argparse::default_arguments::help);
    program.add_argument("-o", "--onnx")
        .default_value(unet_model_path_arg)
        .store_into(unet_model_path_arg)
        .help("path to the UNet ONNX model file.");
    program.add_argument("--cnn")
        .default_value(cnn_model_path_arg)
        .store_into(cnn_model_path_arg)
        .help("path to the CNN base-calling ONNX model file.");
    program.add_argument("-i", "--image-dir")
        .default_value(image_dir_arg)
        .store_into(image_dir_arg)
        .help("directory containing img_XXX_chA/chC/chG/chT.png files.");
    program.add_argument("-j", "--output-json", "--output")
        .default_value(output_dir_arg)
        .store_into(output_dir_arg)
        .help("path of output result directory.");
    program.add_argument("--start")
        .default_value(start_cycle)
        .store_into(start_cycle)
        .help("first cycle index to process.");
    program.add_argument("-n", "--image-count", "--cycles")
        .default_value(cycle_count)
        .store_into(cycle_count)
        .help("number of cycle inference requests to run.");
    program.add_argument("--threshold")
        .default_value(threshold)
        .store_into(threshold)
        .help("UNet probability threshold for binary mask generation.");
    program.add_argument("--min-area")
        .default_value(min_area)
        .store_into(min_area)
        .help("minimum connected-component area kept as a DNA cluster.");
    program.add_argument("--loop")
        .default_value(inference_count)
        .store_into(inference_count)
        .help("timed inference loop count per cycle.");
    program.add_argument("-d", "--device-count")
        .default_value(requested_device_count)
        .store_into(requested_device_count)
        .help("device count, 0 means use all available devices.");
    program.add_argument("--device-list")
        .default_value(device_list_arg)
        .store_into(device_list_arg)
        .help("comma-separated device indices (e.g. 1,2,6); if empty, use sequential devices 0..N-1.");
    program.add_argument("-v", "--verbose")
        .default_value(false)
        .implicit_value(true)
        .store_into(verbose)
        .help("show verbose log.");

    // Normalize short options using the helper shared with the C++ demo family.
    auto preprocessed_arguments = preprocess_args(argc, argv);
    std::vector<const char*> fixed_arguments;
    to_char_argument_vector(preprocessed_arguments, argv, fixed_arguments);
    try {
        program.parse_args(static_cast<int>(fixed_arguments.size()), fixed_arguments.data());
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program << std::endl;
        return EXIT_FAILURE;
    }

    sample::gLogger.setReportableSeverity(
        verbose ? infer1::ILogger::Severity::kVERBOSE : infer1::ILogger::Severity::kERROR);

    // Resolve default relative paths from the build directory back to the demo source tree.
    const auto unet_model_path = resolve_existing_path(unet_model_path_arg);
    const auto cnn_model_path = resolve_existing_path(cnn_model_path_arg);
    const auto image_dir = resolve_existing_path(image_dir_arg);
    const auto output_dir = resolve_output_path(output_dir_arg);

    // Validate all input assets before building RPP engines.
    if (!std::filesystem::exists(unet_model_path)) {
        std::cerr << "Cannot find UNet ONNX model file: " << unet_model_path << std::endl;
        return EXIT_FAILURE;
    }
    if (!std::filesystem::exists(cnn_model_path)) {
        std::cerr << "Cannot find CNN ONNX model file: " << cnn_model_path << std::endl;
        return EXIT_FAILURE;
    }
    if (!std::filesystem::exists(image_dir) || !std::filesystem::is_directory(image_dir)) {
        std::cerr << "Cannot find image directory: " << image_dir << std::endl;
        return EXIT_FAILURE;
    }
    if (cycle_count < 1) {
        std::cerr << "--cycles must be at least 1." << std::endl;
        return EXIT_FAILURE;
    }
    if (inference_count < 1) {
        inference_count = 1;
    }
    if (requested_device_count < 0) {
        std::cerr << "--device-count must be >= 0." << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<int> requested_device_ids;
    try {
        requested_device_ids = parse_device_list(device_list_arg);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    int first_missing_cycle = -1;
    std::vector<int> cycles = collect_existing_cycles(start_cycle, cycle_count, image_dir, first_missing_cycle);
    if (first_missing_cycle >= 0) {
        std::cerr << "No channel images found for cycle " << format_cycle(first_missing_cycle)
                  << "; stopping cycle discovery." << std::endl;
    }
    if (cycles.empty()) {
        std::cerr << "No sequencing cycles found in image directory: " << image_dir << std::endl;
        return EXIT_FAILURE;
    }

    // Resolve the final device list from either --device-list or --device-count.
    const int available_device_count = get_available_device_count();
    int device_count_to_use = requested_device_count;

    if (!requested_device_ids.empty()) {
        if (requested_device_count > 0 &&
            static_cast<int>(requested_device_ids.size()) != requested_device_count) {
            std::cerr << "--device-count (" << requested_device_count
                      << ") must equal --device-list length (" << requested_device_ids.size()
                      << "), or use --device-count 0." << std::endl;
            return EXIT_FAILURE;
        }
        for (int id : requested_device_ids) {
            if (available_device_count <= 0 || id < 0 || id >= available_device_count) {
                std::cerr << "Invalid device id " << id << " in --device-list (valid: 0.."
                          << std::max(0, available_device_count - 1) << ")." << std::endl;
                return EXIT_FAILURE;
            }
        }
        device_count_to_use = static_cast<int>(requested_device_ids.size());
    } else {
        if (requested_device_count > 0 && requested_device_count > available_device_count) {
            std::cerr << "Requested device count (" << requested_device_count
                      << ") exceeds available device count (" << available_device_count << ")." << std::endl;
            return EXIT_FAILURE;
        }
        if (device_count_to_use <= 0) {
            device_count_to_use = available_device_count;
        }
    }

    if (device_count_to_use <= 0) {
        std::cerr << "No available RPP devices found." << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<int> resolved_device_ids;
    if (!requested_device_ids.empty()) {
        resolved_device_ids = requested_device_ids;
    } else {
        resolved_device_ids.reserve(static_cast<size_t>(device_count_to_use));
        for (int i = 0; i < device_count_to_use; ++i) {
            resolved_device_ids.push_back(i);
        }
    }

    if (resolved_device_ids.size() > cycles.size()) {
        resolved_device_ids.resize(cycles.size());
        device_count_to_use = static_cast<int>(resolved_device_ids.size());
        std::cout << "Active device list reduced to " << device_count_to_use
                  << " because only " << cycles.size() << " cycle request(s) are scheduled." << std::endl;
    }

    std::filesystem::create_directories(output_dir);

    const size_t total_requests = cycles.size();
    const auto per_worker_request_indices =
        build_balanced_dispatch_plan(total_requests, static_cast<size_t>(device_count_to_use));

    std::mutex init_mtx;
    std::mutex sync_mtx;
    std::mutex stats_mtx;
    std::mutex error_mtx;
    std::mutex results_mtx;
    std::mutex console_mtx;
    std::mutex dims_mtx;
    std::condition_variable sync_cv;
    size_t ready_worker_count = 0;
    bool start_processing = false;
    std::atomic<size_t> completed_requests{0};
    std::atomic<bool> worker_failed{false};
    std::vector<std::string> worker_errors;
    ModelDimensionsSummary dims_summary;

    std::vector<size_t> per_device_cycles(static_cast<size_t>(device_count_to_use), 0);
    std::vector<size_t> per_device_base_calls(static_cast<size_t>(device_count_to_use), 0);
    std::vector<double> per_device_elapsed_sec(static_cast<size_t>(device_count_to_use), 0.0);
    std::vector<double> per_device_wall_latency_sum_ms(static_cast<size_t>(device_count_to_use), 0.0);
    std::vector<double> per_device_unet_sum_ms(static_cast<size_t>(device_count_to_use), 0.0);
    std::vector<double> per_device_cnn_sum_ms(static_cast<size_t>(device_count_to_use), 0.0);
    std::vector<double> per_device_model_sum_ms(static_cast<size_t>(device_count_to_use), 0.0);
    std::vector<CycleResult> results(total_requests);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(device_count_to_use));

    for (int worker_index = 0; worker_index < device_count_to_use; ++worker_index) {
        const int rt_device = resolved_device_ids[static_cast<size_t>(worker_index)];
        workers.emplace_back([&,
                              worker_index,
                              rt_device]() {
            auto append_error = [&](const std::string& message) {
                worker_failed.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> error_lock(error_mtx);
                    worker_errors.emplace_back(message);
                }
                sync_cv.notify_all();
            };

            size_t cycles_done = 0;
            size_t base_calls_done = 0;
            double wall_latency_sum_ms = 0.0;
            double unet_sum_ms = 0.0;
            double cnn_sum_ms = 0.0;
            double model_sum_ms = 0.0;
            std::chrono::steady_clock::time_point work_start {};
            bool has_started_work = false;

            auto record_device_stats = [&]() {
                const auto work_end = std::chrono::steady_clock::now();
                const double elapsed_sec = has_started_work
                    ? std::chrono::duration<double>(work_end - work_start).count()
                    : 0.0;
                std::lock_guard<std::mutex> stats_lock(stats_mtx);
                per_device_cycles[static_cast<size_t>(worker_index)] = cycles_done;
                per_device_base_calls[static_cast<size_t>(worker_index)] = base_calls_done;
                per_device_elapsed_sec[static_cast<size_t>(worker_index)] = elapsed_sec;
                per_device_wall_latency_sum_ms[static_cast<size_t>(worker_index)] = wall_latency_sum_ms;
                per_device_unet_sum_ms[static_cast<size_t>(worker_index)] = unet_sum_ms;
                per_device_cnn_sum_ms[static_cast<size_t>(worker_index)] = cnn_sum_ms;
                per_device_model_sum_ms[static_cast<size_t>(worker_index)] = model_sum_ms;
            };

            if (rtSetDevice(rt_device) != rtSuccess) {
                append_error(worker_prefix(worker_index, rt_device) + " failed to set RPP device.");
                return;
            }

            std::unique_ptr<Unet> unet;
            std::unique_ptr<Unet> cnn;
            {
                std::lock_guard<std::mutex> init_lock(init_mtx);
                if (worker_failed.load(std::memory_order_acquire)) {
                    return;
                }

                unet = std::make_unique<Unet>(unet_model_path.string());
                if (!unet->init_engine()) {
                    append_error(worker_prefix(worker_index, rt_device) + " failed to initialize UNet engine.");
                    return;
                }

                cnn = std::make_unique<Unet>(cnn_model_path.string());
                if (!cnn->init_engine()) {
                    append_error(worker_prefix(worker_index, rt_device) + " failed to initialize CNN engine.");
                    return;
                }

                if (unet->getInputChannels() != static_cast<int>(CHANNEL_SUFFIXES.size())) {
                    append_error(worker_prefix(worker_index, rt_device) +
                                 " UNet model input channel count is " +
                                 std::to_string(unet->getInputChannels()) + ", expected 4.");
                    return;
                }
                if (cnn->getInputChannels() != static_cast<int>(CHANNEL_SUFFIXES.size())) {
                    append_error(worker_prefix(worker_index, rt_device) +
                                 " CNN model input channel count is " +
                                 std::to_string(cnn->getInputChannels()) + ", expected 4.");
                    return;
                }
                if (cnn->getOutputSize() < BASE_LABELS.size()) {
                    append_error(worker_prefix(worker_index, rt_device) +
                                 " CNN output must contain at least 4 base logits.");
                    return;
                }

                // Warm both contexts before the startup barrier so first-cycle timing is not polluted.
                std::vector<float> warmup_input(unet->getInputSize(), 0.0F);
                std::vector<float> warmup_output;
                float warmup_ms = 0.0F;
                if (!unet->infer(warmup_input, 1, warmup_output, warmup_ms)) {
                    append_error(worker_prefix(worker_index, rt_device) + " UNet warmup failed.");
                    return;
                }

                warmup_input.assign(cnn->getInputSize(), 0.0F);
                if (!cnn->infer(warmup_input, 1, warmup_output, warmup_ms)) {
                    append_error(worker_prefix(worker_index, rt_device) + " CNN warmup failed.");
                    return;
                }

                {
                    std::lock_guard<std::mutex> dims_lock(dims_mtx);
                    if (!dims_summary.available) {
                        dims_summary.available = true;
                        dims_summary.unet_input = dims_to_string(unet->getInputDimensions());
                        dims_summary.unet_output = dims_to_string(unet->getOutputDimensions());
                        dims_summary.cnn_input = dims_to_string(cnn->getInputDimensions());
                        dims_summary.cnn_output = dims_to_string(cnn->getOutputDimensions());
                    }
                }
            }

            {
                std::lock_guard<std::mutex> sync_lock(sync_mtx);
                ++ready_worker_count;
            }
            sync_cv.notify_all();

            {
                std::unique_lock<std::mutex> sync_lock(sync_mtx);
                sync_cv.wait(sync_lock, [&]() {
                    return start_processing || worker_failed.load(std::memory_order_acquire);
                });
            }
            if (worker_failed.load(std::memory_order_acquire)) {
                record_device_stats();
                return;
            }

            work_start = std::chrono::steady_clock::now();
            has_started_work = true;

            for (size_t request_index : per_worker_request_indices[static_cast<size_t>(worker_index)]) {
                if (worker_failed.load(std::memory_order_acquire)) {
                    break;
                }

                const int cycle = cycles[request_index];
                const auto request_start = std::chrono::steady_clock::now();

                std::vector<cv::Mat> channels;
                std::vector<float> input_tensor;
                if (!load_4_channels(cycle,
                                     image_dir,
                                     unet->getInputWidth(),
                                     unet->getInputHeight(),
                                     channels,
                                     input_tensor)) {
                    record_device_stats();
                    append_error(worker_prefix(worker_index, rt_device) +
                                 " no readable channel images for cycle " + format_cycle(cycle) + ".");
                    return;
                }

                std::vector<float> output_data;
                float cluster_inference_ms = 0.0F;
                if (!unet->infer(input_tensor, inference_count, output_data, cluster_inference_ms)) {
                    record_device_stats();
                    append_error(worker_prefix(worker_index, rt_device) +
                                 " UNet inference failed for cycle " + format_cycle(cycle) + ".");
                    return;
                }

                cv::Mat mask = threshold_unet_output(
                    output_data, unet->getOutputWidth(), unet->getOutputHeight(), threshold);
                if (mask.empty()) {
                    record_device_stats();
                    append_error(worker_prefix(worker_index, rt_device) +
                                 " failed to build mask for cycle " + format_cycle(cycle) + ".");
                    return;
                }

                auto clusters = get_cluster_centers(mask, min_area);
                float cnn_inference_ms = 0.0F;
                auto calls = call_cluster_bases(clusters, channels, *cnn, inference_count, cnn_inference_ms);
                const std::string sequence = called_sequence(calls);
                const InferenceTiming timing = make_inference_timing(cluster_inference_ms, cnn_inference_ms);

                if (!save_inference_images(cycle, output_dir, channels, mask, calls)) {
                    record_device_stats();
                    append_error(worker_prefix(worker_index, rt_device) +
                                 " failed to save output images for cycle " + format_cycle(cycle) + ".");
                    return;
                }

                const auto request_end = std::chrono::steady_clock::now();
                const double wall_latency_ms =
                    std::chrono::duration<double, std::milli>(request_end - request_start).count();
                wall_latency_sum_ms += wall_latency_ms;
                unet_sum_ms += static_cast<double>(timing.cluster_ms);
                cnn_sum_ms += static_cast<double>(timing.cnn_ms);
                model_sum_ms += static_cast<double>(timing.total_ms);

                CycleResult result;
                result.processed = true;
                result.cycle = cycle;
                result.worker_index = worker_index;
                result.device_id = rt_device;
                result.cluster_count = clusters.size();
                result.call_count = calls.size();
                result.sequence = sequence;
                result.centers = format_call_centers(calls);
                result.timing = timing;
                result.wall_latency_ms = wall_latency_ms;

                {
                    std::lock_guard<std::mutex> results_lock(results_mtx);
                    results[request_index] = std::move(result);
                }

                ++cycles_done;
                base_calls_done += calls.size();
                completed_requests.fetch_add(1, std::memory_order_relaxed);
            }

            record_device_stats();
            {
                std::lock_guard<std::mutex> console_lock(console_mtx);
                clear_console_line();
                std::cout << worker_prefix(worker_index, rt_device) << " complete" << std::endl;
            }
        });
    }

    std::chrono::steady_clock::time_point start_time;
    const auto init_start_time = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> console_lock(console_mtx);
        std::cout << "STARTUP" << std::endl;
        print_initialization_line(
            0,
            static_cast<size_t>(device_count_to_use),
            init_start_time,
            false);
    }
    {
        std::unique_lock<std::mutex> sync_lock(sync_mtx);
        while (ready_worker_count != static_cast<size_t>(device_count_to_use) &&
               !worker_failed.load(std::memory_order_acquire)) {
            sync_cv.wait_for(sync_lock, std::chrono::milliseconds(500));
            const size_t initialized_workers = ready_worker_count;
            if (initialized_workers == static_cast<size_t>(device_count_to_use) ||
                worker_failed.load(std::memory_order_acquire)) {
                break;
            }
            sync_lock.unlock();
            {
                std::lock_guard<std::mutex> console_lock(console_mtx);
                print_initialization_line(
                    initialized_workers,
                    static_cast<size_t>(device_count_to_use),
                    init_start_time,
                    false);
            }
            sync_lock.lock();
        }

        const size_t initialized_workers = ready_worker_count;
        sync_lock.unlock();
        {
            std::lock_guard<std::mutex> console_lock(console_mtx);
            print_initialization_line(
                initialized_workers,
                static_cast<size_t>(device_count_to_use),
                init_start_time,
                true);
        }
        sync_lock.lock();

        if (!worker_failed.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> dims_lock(dims_mtx);
                print_run_configuration(
                    unet_model_path,
                    cnn_model_path,
                    image_dir,
                    output_dir,
                    cycle_count,
                    total_requests,
                    inference_count,
                    resolved_device_ids,
                    dims_summary);
            }
            for (int worker_index = 0; worker_index < device_count_to_use; ++worker_index) {
                const int rt_device = resolved_device_ids[static_cast<size_t>(worker_index)];
                const size_t assigned_cycles = per_worker_request_indices[static_cast<size_t>(worker_index)].size();
                std::cout << worker_prefix(worker_index, rt_device)
                          << " ready | assigned "
                          << assigned_cycles << " cycles / "
                          << channel_image_count(assigned_cycles) << " channel images" << std::endl;
            }
            std::cout << "PROGRESS" << std::endl;
            start_time = std::chrono::steady_clock::now();
        }
        start_processing = true;
    }
    sync_cv.notify_all();

    std::atomic<bool> progress_done{false};
    std::thread progress_thread;
    if (!worker_failed.load(std::memory_order_acquire)) {
        progress_thread = std::thread([&]() {
            while (!progress_done.load(std::memory_order_acquire)) {
                {
                    std::lock_guard<std::mutex> console_lock(console_mtx);
                    print_progress_line(
                        completed_requests.load(std::memory_order_acquire),
                        total_requests,
                        inference_count,
                        start_time,
                        false);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }

            {
                std::lock_guard<std::mutex> console_lock(console_mtx);
                print_progress_line(
                    completed_requests.load(std::memory_order_acquire),
                    total_requests,
                    inference_count,
                    start_time,
                    true);
            }
        });
    }

    for (auto& worker : workers) {
        worker.join();
    }
    progress_done.store(true, std::memory_order_release);
    if (progress_thread.joinable()) {
        progress_thread.join();
    }

    if (worker_failed.load(std::memory_order_acquire) || completed_requests.load() != total_requests) {
        for (const auto& error : worker_errors) {
            std::cerr << error << std::endl;
        }
        std::cerr << "NGS UNet multi-card inference did not finish successfully." << std::endl;
        return EXIT_FAILURE;
    }

    const auto end_time = std::chrono::steady_clock::now();
    const double wall_clock_sec = std::chrono::duration<double>(end_time - start_time).count();
    const auto wall_clock_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

    std::vector<DevicePerformance> device_performance;
    device_performance.reserve(static_cast<size_t>(device_count_to_use));
    for (int worker_index = 0; worker_index < device_count_to_use; ++worker_index) {
        const size_t cycles_done = per_device_cycles[static_cast<size_t>(worker_index)];
        const size_t base_calls_done = per_device_base_calls[static_cast<size_t>(worker_index)];
        const double elapsed_sec = per_device_elapsed_sec[static_cast<size_t>(worker_index)];
        const double latency_sum_ms = per_device_wall_latency_sum_ms[static_cast<size_t>(worker_index)];
        const double unet_sum_ms = per_device_unet_sum_ms[static_cast<size_t>(worker_index)];
        const double cnn_sum_ms = per_device_cnn_sum_ms[static_cast<size_t>(worker_index)];
        const double model_sum_ms = per_device_model_sum_ms[static_cast<size_t>(worker_index)];

        DevicePerformance stats;
        stats.worker_index = worker_index;
        stats.device_id = resolved_device_ids[static_cast<size_t>(worker_index)];
        stats.cycles = cycles_done;
        stats.channel_images = channel_image_count(cycles_done);
        stats.base_calls = base_calls_done;
        stats.elapsed_sec = elapsed_sec;
        stats.throughput_cps = (elapsed_sec > 0.0) ? (static_cast<double>(cycles_done) / elapsed_sec) : 0.0;
        stats.average_wall_latency_ms =
            (cycles_done > 0) ? (latency_sum_ms / static_cast<double>(cycles_done)) : 0.0;
        stats.average_unet_ms =
            (cycles_done > 0) ? (unet_sum_ms / static_cast<double>(cycles_done)) : 0.0;
        stats.average_cnn_sum_ms =
            (cycles_done > 0) ? (cnn_sum_ms / static_cast<double>(cycles_done)) : 0.0;
        stats.average_cnn_patch_ms =
            (base_calls_done > 0) ? (cnn_sum_ms / static_cast<double>(base_calls_done)) : 0.0;
        stats.average_model_ms =
            (cycles_done > 0) ? (model_sum_ms / static_cast<double>(cycles_done)) : 0.0;
        device_performance.emplace_back(stats);
    }

    const double aggregate_cps =
        (wall_clock_sec > 0.0) ? (static_cast<double>(completed_requests.load()) / wall_clock_sec) : 0.0;

    double total_wall_latency_ms = 0.0;
    double total_unet_ms = 0.0;
    double total_cnn_ms = 0.0;
    double total_model_ms = 0.0;
    size_t total_base_calls = 0;
    for (const auto& device : device_performance) {
        total_wall_latency_ms += device.average_wall_latency_ms * static_cast<double>(device.cycles);
        total_unet_ms += device.average_unet_ms * static_cast<double>(device.cycles);
        total_cnn_ms += device.average_cnn_sum_ms * static_cast<double>(device.cycles);
        total_model_ms += device.average_model_ms * static_cast<double>(device.cycles);
        total_base_calls += device.base_calls;
    }
    const double average_wall_latency_ms =
        (completed_requests.load() > 0)
            ? (total_wall_latency_ms / static_cast<double>(completed_requests.load()))
            : 0.0;
    const double average_unet_ms =
        (completed_requests.load() > 0)
            ? (total_unet_ms / static_cast<double>(completed_requests.load()))
            : 0.0;
    const double average_cnn_sum_ms =
        (completed_requests.load() > 0)
            ? (total_cnn_ms / static_cast<double>(completed_requests.load()))
            : 0.0;
    const double average_cnn_patch_ms =
        (total_base_calls > 0)
            ? (total_cnn_ms / static_cast<double>(total_base_calls))
            : 0.0;
    const double average_model_ms =
        (completed_requests.load() > 0)
            ? (total_model_ms / static_cast<double>(completed_requests.load()))
            : 0.0;

    for (size_t request_index = 0; request_index < results.size(); ++request_index) {
        if (!results[request_index].processed) {
            std::cerr << "Missing result for request index " << request_index << "." << std::endl;
            return EXIT_FAILURE;
        }
    }

    if (!write_result_files(output_dir, results, device_performance, wall_clock_ms, wall_clock_sec, aggregate_cps)) {
        return EXIT_FAILURE;
    }

    print_performance_summary(
        completed_requests.load(),
        wall_clock_ms,
        wall_clock_sec,
        aggregate_cps,
        inference_count,
        total_base_calls,
        average_wall_latency_ms,
        average_unet_ms,
        average_cnn_sum_ms,
        average_cnn_patch_ms,
        average_model_ms,
        device_performance);
    std::cout << "Result directory saved -> " << output_dir.string() << std::endl;

    return completed_requests.load() > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
