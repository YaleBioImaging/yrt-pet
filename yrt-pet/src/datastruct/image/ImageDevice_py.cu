/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/image/ImageDevice.cuh"

#include "yrt-pet/datastruct/image/Image.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_imagedevice(py::module& m)
{
	auto c = py::class_<ImageDevice, ImageBase>(m, "ImageDevice");

	c.def(
	    "copyFromNumpy",
	    [](ImageDevice& self, py::buffer& np_data)
	    {
		    try
		    {
			    const py::buffer_info buffer = np_data.request();
			    if (buffer.ndim != 4 && buffer.ndim != 3)
			    {
				    throw std::invalid_argument(
				        "The buffer given has to have 3 or 4 dimensions");
			    }
			    if (buffer.format != py::format_descriptor<float>::format())
			    {
				    throw std::invalid_argument(
				        "The buffer given has to have a float32 format");
			    }
			    std::vector<ssize_t> dims = {
			        self.getParams().nt, self.getParams().nz,
			        self.getParams().ny, self.getParams().nx};
			    for (int i = 0; i < buffer.ndim; i++)
			    {
				    if (buffer.shape[i] != dims[buffer.ndim == 4 ? i : i + 1])
				    {
					    throw std::invalid_argument(
					        "The buffer shape does not match with the image "
					        "parameters");
				    }
			    }

			    self.transferToDeviceMemory(
			        reinterpret_cast<float*>(buffer.ptr), true);
		    }
		    catch (const std::exception& e)
		    {
			    std::cerr << "Error in given buffer: " << e.what() << std::endl;
		    }
	    },
	    "Copy from a given numpy array to device", "numpy_array"_a);
	c.def(
	    "transferToHostMemory",
	    [](const ImageDevice& self)
	    {
		    const auto& params = self.getParams();
		    auto hostImage = std::make_unique<ImageOwned>(params);
		    hostImage->allocate();
		    self.transferToHostMemory(hostImage.get(), true);
		    return hostImage;
	    },
	    "Copy image to a new host-side image and return it");
	c.def(
	    "transferToHostMemory",
	    [](ImageDevice& self, Image* img) { self.transferToHostMemory(img); },
	    "Copy image to a given host-side Image", "out"_a);
	c.def(
	    "copyFromDeviceImage", [](ImageDevice* self, const ImageDevice* other)
	    { self->copyFromDeviceImage(other, true); },
	    "Copy from a given device image", "src_device_image"_a);
	c.def(
	    "copyFromHostImage", [](ImageDevice* self, const Image* other)
	    { self->copyFromHostImage(other, true); },
	    "Copy from a given host image", "src_host_image"_a);

	c.def("addFirstImageToSecond", &ImageDevice::addFirstImageToSecond,
	      "img_out"_a);
	c.def("applyThreshold", &ImageDevice::applyThreshold, "mask_image"_a,
	      "threshold"_a, "val_le_scale"_a, "val_le_off"_a, "val_gt_scale"_a,
	      "val_gt_off"_a);
	c.def("writeToFile", &ImageDevice::writeToFile, "image_fname"_a);
	c.def("getNumFrames", &ImageDevice::getNumFrames);

	c.def(
	    "applyThresholdDevice",
	    [](ImageDevice& self, const ImageDevice* maskImg, const float threshold,
	       const float val_le_scale, const float val_le_off,
	       const float val_gt_scale, const float val_gt_off)
	    {
		    self.applyThresholdDevice(maskImg, threshold, val_le_scale,
		                              val_le_off, val_gt_scale, val_gt_off,
		                              true);
	    },
	    "mask_image"_a, "threshold"_a, "val_le_scale"_a, "val_le_off"_a,
	    "val_gt_scale"_a, "val_gt_off"_a);

	auto c_owned =
	    py::class_<ImageDeviceOwned, ImageDevice>(m, "ImageDeviceOwned");
	c_owned.def(
	    py::init(
	        [](const ImageParams& imgParams)
	        { return std::make_unique<ImageDeviceOwned>(imgParams, nullptr); }),
	    "Create ImageDevice using image parameters (will not allocate)",
	    "img_params"_a);
	c_owned.def(
	    py::init(
	        [](const std::string& filename)
	        { return std::make_unique<ImageDeviceOwned>(filename, nullptr); }),
	    "Create ImageDevice using filename (will allocate)", "filename"_a);
	c_owned.def(
	    py::init(
	        [](const ImageParams& imgParams, const std::string& filename)
	        {
		        return std::make_unique<ImageDeviceOwned>(imgParams, filename,
		                                                  nullptr);
	        }),
	    "Create ImageDevice using image parameters and filename (will "
	    "allocate)",
	    "img_params"_a, "filename"_a);
	c_owned.def(
	    py::init(
	        [](const Image* img_ptr)
	        { return std::make_unique<ImageDeviceOwned>(img_ptr, nullptr); }),
	    "Create a ImageDevice using a host-side Image (will allocate)",
	    "img"_a);
	c_owned.def("allocate",
	            [](ImageDeviceOwned& self) { self.allocate(true); });

	auto c_alias =
	    py::class_<ImageDeviceAlias, ImageDevice>(m, "ImageDeviceAlias");
	c_alias.def(
	    py::init(
	        [](const ImageParams& imgParams)
	        { return std::make_unique<ImageDeviceAlias>(imgParams, nullptr); }),
	    "Create ImageDevice using image parameters (will not allocate)",
	    "img_params"_a);
	c_alias.def("getDevicePointer", &ImageDeviceAlias::getDevicePointerInULL);
	c_alias.def("setDevicePointer",
	            static_cast<void (ImageDeviceAlias::*)(size_t)>(
	                &ImageDeviceAlias::setDevicePointer),
	            "Set a device address for the image array. For "
	            "usage with PyTorch, use \'myArray.data_ptr()\'",
	            "data_ptr"_a);
	c_alias.def("isDevicePointerSet", &ImageDeviceAlias::isDevicePointerSet,
	            "Returns true if the device pointer is not null");
}
}  // namespace yrt
