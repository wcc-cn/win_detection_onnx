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

