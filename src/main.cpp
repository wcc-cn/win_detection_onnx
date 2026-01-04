#include <iostream>
#include <string>
#include <filesystem>
#include <vector>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>


struct Label
{
	cv::Rect box;
	int target_id;
	float target_conf;
};



int main()
{
	// init onnx model
	std::filesystem::path model_path = "./model/yolo11m_sim.onnx";
	Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "onnx_cpu");
	Ort::SessionOptions opts; 
	Ort::Session session(env, model_path.c_str(), opts);

	// prepare input
	int onnx_input_h{ 640 };
	int onnx_input_w{ 640 };
	cv::Mat src_img = cv::imread("./img/1.jpg");
	cv::Mat input_img;
	input_img = cv::dnn::blobFromImage(src_img, 1 / 255.0, cv::Size(onnx_input_w, onnx_input_h), cv::Scalar(0, 0, 0), true, false);

	std::vector<float> input_tensor_values;
	input_tensor_values.resize(onnx_input_w * onnx_input_h * 3);
	memcpy(input_tensor_values.data(), input_img.ptr<float>(), input_tensor_values.size() * sizeof(float));

	Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

	std::vector<int64_t> input_tensor_shape {1, 3, 640, 640};
	Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(), input_tensor_values.size(), input_tensor_shape.data(), input_tensor_shape.size());

	const char* input_names[] = { "images" };
	const char* output_names[] = { "output0" };

	std::vector<Ort::Value> outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

	Ort::Value& output_tensor_value = outputs[0];

	auto output_shape = output_tensor_value.GetTensorTypeAndShapeInfo(); // (1, 84, 8400)

	float* output_data = output_tensor_value.GetTensorMutableData<float>();

	int target_num{ static_cast<int>(output_shape.GetShape()[2]) };

	std::vector<Label> labels;
	std::vector<cv::Rect> boxes;
	std::vector<float> scores;
	std::vector<int> class_ids;
	for (int j = 0; j < target_num; ++j)
	{
		float x = output_data[j + target_num * 0];
		float y = output_data[j + target_num * 1];
		float w = output_data[j + target_num * 2];
		float h = output_data[j + target_num * 3];

		float max_conf{ 0.0f };
		int max_conf_idx{ 0 };
		for (int i = 4; i<output_shape.GetShape()[1]; ++i)
		{
			if (output_data[j + target_num * i] > max_conf)
			{
				max_conf = output_data[j + target_num * i];
				max_conf_idx = i - 4;
			}
		}
		if (max_conf < 0.5)
			continue;

		int left_top_x = (x - w / 2) * src_img.cols/ onnx_input_w;
		int left_top_y = (y - h / 2) * src_img.rows/ onnx_input_h;
		int width = w * src_img.cols / onnx_input_w;
		int height = h * src_img.rows / onnx_input_h;

		Label label{cv::Rect(left_top_x, left_top_y, width, height), max_conf_idx , max_conf};
		labels.push_back(label);
		scores.push_back(max_conf);
		class_ids.push_back(max_conf_idx);
		boxes.push_back(cv::Rect(left_top_x, left_top_y, width, height));
	}
	std::vector<int> indices;
	cv::dnn::NMSBoxesBatched(boxes, scores, class_ids, 0.5, 0.5, indices);
	for (int i : indices)
	{
		cv::rectangle(src_img, labels[i].box, (255, 0, 0));
	}

	cv::imwrite("result_infer.png", src_img);

}