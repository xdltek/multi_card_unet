/**
 * @file unet.cpp
 * @brief Implements RPP model creation and execution. See ngs_unet/README.md for the full workflow.
 */
#include "unet.h"

#include "logger.h"
#include "parser_api.h"
#include "sampleCommon.h"

#include <cstring>
#include <iostream>
#include <stdexcept>

/**
 * @brief Interpret common RPP binding ranks as channel/height/width metadata.
 * @param dims Binding dimensions reported by the RPP engine.
 * @param channels Output channel count.
 * @param height Output height.
 * @param width Output width.
 * @return True when dims can be interpreted by this demo.
 */
bool Unet::parse_chw_dims(const infer1::Dims& dims, int& channels, int& height, int& width)
{
    channels = 0;
    height = 0;
    width = 0;

    // Rank-4 tensors are treated as NCHW, with batch fixed to 1 for this demo.
    if (dims.nbDims == 4) {
        channels = dims.d[1];
        height = dims.d[2];
        width = dims.d[3];
        return true;
    }
    // Rank-3 tensors are treated as CHW, which is how these RPP bindings are reported.
    if (dims.nbDims == 3) {
        channels = dims.d[0];
        height = dims.d[1];
        width = dims.d[2];
        return true;
    }
    // Rank-2 tensors are single-channel image planes.
    if (dims.nbDims == 2) {
        channels = 1;
        height = dims.d[0];
        width = dims.d[1];
        return true;
    }
    // Rank-1 tensors are classifier logits, such as the CNN A/C/G/T output.
    if (dims.nbDims == 1) {
        channels = dims.d[0];
        height = 1;
        width = 1;
        return true;
    }

    return false;
}

/**
 * @brief Build the RPP engine and cache model binding metadata for later inference.
 * @return True when engine creation, binding parsing, and buffer allocation succeed.
 */
bool Unet::init_engine()
{
    // createInferBuilder: create the RPP builder that compiles the ONNX model for the card.
    std::unique_ptr<infer1::IBuilder> builder {infer1::createInferBuilder(sample::gLogger.getLogger())};
    if (builder == nullptr) {
        std::cerr << "Unable to create builder object." << std::endl;
        return false;
    }

    // createNetwork: allocate the in-memory network definition that the parser fills.
    std::unique_ptr<infer1::INetworkDefinition> network {builder->createNetwork()};
    if (network == nullptr) {
        std::cerr << "Unable to create network object." << std::endl;
        return false;
    }

    // createBuilderConfig: collect precision and workspace settings for engine build.
    std::unique_ptr<infer1::IBuilderConfig> config {builder->createBuilderConfig()};
    if (config == nullptr) {
        std::cerr << "Unable to create config object." << std::endl;
        return false;
    }

    // createParser: prepare ONNX parsing so model layers can populate the RPP network.
    std::unique_ptr<onnxparser::IParser> parser {onnxparser::createParser(*network, sample::gLogger.getLogger())};
    if (parser == nullptr) {
        std::cerr << "Unable to create ONNX parser for model file: " << onnx_model_path_ << std::endl;
        return false;
    }
    // onnx_parser: read the ONNX bytes and convert the graph into the RPP network definition.
    if (onnx_parser(onnx_model_path_, builder.get(), network.get(), parser.get()) != 0) {
        return false;
    }

    // Configure a single-image demo engine with BF16 precision and 1 GiB build workspace.
    builder->setMaxBatchSize(1);
    config->setMaxWorkspaceSize(static_cast<size_t>(1_GiB));
    config->setFlag(BuilderFlag::kBF16);

    // buildEngineWithConfig: compile the parsed network into an executable RPP engine.
    engine_ptr_ = std::shared_ptr<infer1::IEngine>(builder->buildEngineWithConfig(*network, *config));
    if (!engine_ptr_) {
        std::cerr << "Failed to build RPP engine for model file: " << onnx_model_path_ << std::endl;
        return false;
    }

    // Cache the first input and output binding names, dimensions, and data types.
    infer1::DataType input_data_type {};
    infer1::DataType output_data_type {};
    for (int i = 0; i < engine_ptr_->getNbBindings(); ++i) {
        if (engine_ptr_->bindingIsInput(i) && input_name_.empty()) {
            input_name_ = engine_ptr_->getBindingName(i);
            input_dimensions_ = engine_ptr_->getBindingDimensions(i);
            input_data_type = engine_ptr_->getBindingDataType(i);
            input_tensor_size_ = static_cast<size_t>(samplesCommon::volume(input_dimensions_));
            if (!parse_chw_dims(input_dimensions_, input_channels_, input_height_, input_width_)) {
                std::cerr << "Unsupported input dimensions." << std::endl;
                return false;
            }
        } else if (!engine_ptr_->bindingIsInput(i) && output_name_.empty()) {
            int output_channels = 0;
            output_name_ = engine_ptr_->getBindingName(i);
            output_dimensions_ = engine_ptr_->getBindingDimensions(i);
            output_data_type = engine_ptr_->getBindingDataType(i);
            output_tensor_size_ = static_cast<size_t>(samplesCommon::volume(output_dimensions_));
            if (!parse_chw_dims(output_dimensions_, output_channels, output_height_, output_width_)) {
                std::cerr << "Unsupported output dimensions." << std::endl;
                return false;
            }
        }
    }

    // The demo assumes one float input and one float output for both UNet and CNN.
    if (input_name_.empty() || output_name_.empty()) {
        std::cerr << "Model must expose at least one input and one output binding." << std::endl;
        return false;
    }
    if (input_data_type != infer1::DataType::kFLOAT || output_data_type != infer1::DataType::kFLOAT) {
        std::cerr << "This demo expects float input and output tensors." << std::endl;
        return false;
    }

    // RppBufferManager: allocate paired host and device buffers for all engine bindings.
    buffer_ptr_ = std::make_shared<samplesCommon::RppBufferManager>(engine_ptr_);
    if (buffer_ptr_ == nullptr) {
        return false;
    }

    // createExecutionContext: create reusable runtime state for repeated cycle inference.
    context_ptr_.reset(engine_ptr_->createExecutionContext());
    if (context_ptr_ == nullptr) {
        std::cerr << "Unable to create execution context." << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Copy one prepared input tensor to the RPP card, execute the model, and return host output.
 * @param input_tensor Flattened float tensor matching the model input binding size.
 * @param inference_count Number of timed execute calls after the warmup call.
 * @param output_data Output flattened float tensor copied from the RPP output binding.
 * @param average_ms Output average model execution time in milliseconds.
 * @return True when the input copy, execution, and output copy complete successfully.
 */
bool Unet::infer(const std::vector<float>& input_tensor,
                 int inference_count,
                 std::vector<float>& output_data,
                 float& average_ms)
{
    if (input_tensor.size() != input_tensor_size_) {
        std::cerr << "Input tensor size mismatch. Expected " << input_tensor_size_
                  << " floats, got " << input_tensor.size() << "." << std::endl;
        return false;
    }
    if (inference_count < 1) {
        inference_count = 1;
    }

    try {
        // Host staging buffer receives the preprocessed image or patch tensor.
        std::memcpy(buffer_ptr_->getHostBuffer(input_name_),
                    input_tensor.data(),
                    input_tensor_size_ * sizeof(float));
        // copyInputToDevice: copy host input memory to the RPP card device buffer.
        buffer_ptr_->copyInputToDevice();

        bool ok = true;
        if (!warmed_up_) {
            // execute: warm up the RPP execution context before timing user-requested loops.
            ok = context_ptr_->execute(1, buffer_ptr_->getDeviceBindings().data());
            if (!ok) {
                sample::LOG_ERROR() << "Warmup inference failed." << std::endl;
                return false;
            }
            warmed_up_ = true;
        }

        samplesCommon::PreciseCpuTimer infer_timer;
        infer_timer.start();
        // execute: run the compiled model on the RPP card for timing and inference output.
        for (int i = 0; i < inference_count; ++i) {
            ok = context_ptr_->execute(1, buffer_ptr_->getDeviceBindings().data());
            if (!ok) {
                sample::LOG_ERROR() << "RPP execute returned false." << std::endl;
                return false;
            }
        }
        infer_timer.stop();
        average_ms = infer_timer.milliseconds() / static_cast<float>(inference_count);

        // copyOutputToHost: copy RPP device output back to host memory for postprocessing.
        buffer_ptr_->copyOutputToHost();
        const float* output_ptr = static_cast<const float*>(buffer_ptr_->getHostBuffer(output_name_));
        output_data.assign(output_ptr, output_ptr + output_tensor_size_);
    } catch (const std::exception& e) {
        std::cerr << "RPP inference failed: " << e.what() << std::endl;
        return false;
    } catch (int error_code) {
        std::cerr << "RPP inference failed with error code: " << error_code << std::endl;
        return false;
    } catch (...) {
        std::cerr << "RPP inference failed with an unknown error." << std::endl;
        return false;
    }

    return true;
}
