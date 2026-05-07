/**
 * @file unet.h
 * @brief RPP runtime model wrapper. See ngs_unet/README.md for the full workflow.
 */
#ifndef XDLTEK_SAMPLES_NGS_UNET_H
#define XDLTEK_SAMPLES_NGS_UNET_H

#include "rpp_buffer_manager.h"

#include <memory>
#include <string>
#include <vector>

class Unet {
public:
    /**
     * @brief Store the ONNX path for a model that will later be compiled by RPP.
     * @param onnx_path Path to the ONNX model file.
     */
    explicit Unet(const std::string& onnx_path)
        : onnx_model_path_(onnx_path) {}

    /**
     * @brief Parse ONNX, build an RPP engine, and allocate host/device I/O buffers.
     * @return True when the model engine, context, and buffers are ready.
     */
    bool init_engine();

    /**
     * @brief Copy a prepared float tensor to the RPP input binding and run inference.
     * @param input_tensor Flattened input tensor matching getInputSize().
     * @param inference_count Number of timed execute calls after warmup.
     * @param output_data Output flattened float tensor copied back from the device.
     * @param average_ms Output average inference time in milliseconds.
     * @return True when inference and output copy succeed.
     */
    bool infer(const std::vector<float>& input_tensor,
               int inference_count,
               std::vector<float>& output_data,
               float& average_ms);

    /** @brief Return model input channel count from the first input binding. */
    int getInputChannels() const { return input_channels_; }
    /** @brief Return model input width from the first input binding. */
    int getInputWidth() const { return input_width_; }
    /** @brief Return model input height from the first input binding. */
    int getInputHeight() const { return input_height_; }
    /** @brief Return model output width from the first output binding. */
    int getOutputWidth() const { return output_width_; }
    /** @brief Return model output height from the first output binding. */
    int getOutputHeight() const { return output_height_; }
    /** @brief Return the input tensor element count. */
    size_t getInputSize() const { return input_tensor_size_; }
    /** @brief Return the output tensor element count. */
    size_t getOutputSize() const { return output_tensor_size_; }

    /** @brief Return raw RPP input dimensions for logging and validation. */
    infer1::Dims getInputDimensions() const { return input_dimensions_; }
    /** @brief Return raw RPP output dimensions for logging and validation. */
    infer1::Dims getOutputDimensions() const { return output_dimensions_; }

private:
    /**
     * @brief Interpret RPP tensor dimensions as channel/height/width metadata.
     * @param dims Binding dimensions reported by RPP.
     * @param channels Output channel count.
     * @param height Output height.
     * @param width Output width.
     * @return True when the binding rank is supported by this demo.
     */
    static bool parse_chw_dims(const infer1::Dims& dims, int& channels, int& height, int& width);

    // RPP engine state shared by UNet segmentation and CNN base-calling models.
    std::shared_ptr<infer1::IEngine> engine_ptr_ {nullptr};
    std::shared_ptr<samplesCommon::RppBufferManager> buffer_ptr_ {nullptr};
    std::unique_ptr<infer1::IExecutionContext> context_ptr_ {nullptr};

    // Parsed binding metadata used to validate preprocessing and postprocessing shapes.
    int input_channels_ = 0;
    int input_width_ = 0;
    int input_height_ = 0;
    int output_width_ = 0;
    int output_height_ = 0;
    size_t input_tensor_size_ = 0;
    size_t output_tensor_size_ = 0;
    std::string onnx_model_path_;

    std::string input_name_;
    std::string output_name_;
    infer1::Dims input_dimensions_;
    infer1::Dims output_dimensions_;
    // The first execute call warms the model before timed inference loops.
    bool warmed_up_ = false;
};

#endif // XDLTEK_SAMPLES_NGS_UNET_H
