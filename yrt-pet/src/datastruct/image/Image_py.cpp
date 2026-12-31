/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/image/Image.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_image(py::module& m)
{
	auto c = py::class_<Image, ImageBase>(m, "Image", py::buffer_protocol());
	c.def_buffer(
	    [](Image& img) -> py::buffer_info
	    {
		    Array4DBase<float>& d = img.getData();
		    return py::buffer_info(d.getRawPointer(), sizeof(float),
		                           py::format_descriptor<float>::format(), 4,
		                           d.getDims(), d.getStrides());
	    });
	c.def("isMemoryValid", &Image::isMemoryValid);
	c.def("copyFromImage", &Image::copyFromImage, py::arg("source_image"));
	c.def("multWithScalar", &Image::multWithScalar, py::arg("scalar"));
	c.def("addFirstImageToSecond", &Image::addFirstImageToSecond,
	      py::arg("second_image"));
	c.def("applyThreshold", &Image::applyThreshold, py::arg("mask_image"),
	      py::arg("threshold"), py::arg("val_le_scale"), py::arg("val_le_off"),
	      py::arg("val_gt_scale"), py::arg("val_gt_off"));
	c.def("applyThresholdBroadcast", &Image::applyThresholdBroadcast,
	      py::arg("mask_image"), py::arg("threshold"), py::arg("val_le_scale"),
	      py::arg("val_le_off"), py::arg("val_gt_scale"),
	      py::arg("val_gt_off"));

	c.def("dotProduct", &Image::dotProduct, py::arg("y"));
	c.def("getRadius", &Image::getRadius);
	c.def("getParams", &Image::getParams);
	c.def("interpolateImage",
	      static_cast<float (Image::*)(const Vector3D& pt, const Image& sens,
	                                   frame_t frame) const>(
	          &Image::interpolateImage),
	      py::arg("pt"), py::arg("sens"), py::arg("frame") = 0);
	c.def(
	    "interpolateImage",
	    static_cast<float (Image::*)(const Vector3D& pt, frame_t frame) const>(
	        &Image::interpolateImage),
	    py::arg("pt"), py::arg("frame") = 0);
	c.def(
	    "updateImageInterpolate",
	    [](Image& img, const Vector3D& pt, float value, frame_t frame,
	       bool mult_flag)
	    {
		    if (mult_flag)
		    {
			    img.updateImageInterpolate<true>(pt, value, frame);
		    }
		    else
		    {
			    img.updateImageInterpolate<false>(pt, value, frame);
		    }
	    },
	    py::arg("pt"), py::arg("value"), py::arg("frame") = 0,
	    py::arg("mult_flag") = false);
	c.def("assignImageInterpolate", &Image::assignImageInterpolate,
	      py::arg("pt"), py::arg("value"), py::arg("frame") = 0);
	c.def(
	    "nearestNeighbor",
	    [](const Image& img, const Vector3D& pt) -> py::tuple
	    {
		    ssize_t pi, pj, pk;
		    float val = img.nearestNeighbor(pt, &pi, &pj, &pk);
		    return py::make_tuple(val, pi, pj, pk);
	    },
	    py::arg("pt"));
	c.def(
	    "updateImageNearestNeighbor",
	    [](Image& img, const Vector3D& pt, float value, frame_t frame,
	       bool mult_flag)
	    {
		    if (mult_flag)
		    {
			    img.updateImageNearestNeighbor<true>(pt, value, frame);
		    }
		    else
		    {
			    img.updateImageNearestNeighbor<false>(pt, value, frame);
		    }
	    },
	    py::arg("pt"), py::arg("value"), py::arg("frame") = 0,
	    py::arg("mult_flag") = false);
	c.def("assignImageNearestNeighbor", &Image::assignImageNearestNeighbor,
	      py::arg("pt"), py::arg("value"), py::arg("frame") = 0);
	c.def(
	    "getNearestNeighborIdx",
	    [](const Image& img, const Vector3D& pt) -> py::tuple
	    {
		    ssize_t pi, pj, pk;
		    img.getNearestNeighborIdx(pt, &pi, &pj, &pk);
		    return py::make_tuple(pi, pj, pk);
	    },
	    py::arg("pt"));
	c.def("getArray", &Image::getArray);
	c.def("transformImage",
	      static_cast<std::unique_ptr<ImageOwned> (Image::*)(
	          const Vector3D& rotation, const Vector3D& translation) const>(
	          &Image::transformImage),
	      py::arg("rotation"), py::arg("translation"));
	c.def("transformImage",
	      static_cast<std::unique_ptr<ImageOwned> (Image::*)(
	          const transform_t& t) const>(&Image::transformImage),
	      py::arg("transform"));
	c.def("resampleImage",
	      static_cast<std::unique_ptr<ImageOwned> (Image::*)(
	          const ImageParams& imageRef) const>(&Image::resampleImage),
	      py::arg("image_params_ref"));
	c.def("resampleImage",
	      static_cast<std::unique_ptr<ImageOwned> (Image::*)(
	          const Image& imageRef) const>(&Image::resampleImage),
	      py::arg("image_ref"));
	c.def("writeToFile", &Image::writeToFile, py::arg("filename"));
	c.def("getNumFrames", &Image::getNumFrames);

	auto c_alias = py::class_<ImageAlias, Image>(m, "ImageAlias");
	c_alias.def(py::init<const ImageParams&>(), py::arg("img_params"));
	c_alias.def(
	    "bind",
	    [](ImageAlias& self, py::buffer& np_data)
	    {
		    py::buffer_info buffer = np_data.request();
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
		        self.getNumFrames(), self.getParams().nz, self.getParams().ny,
		        self.getParams().nx};
		    for (int i = 0; i < buffer.ndim; i++)
		    {
			    if (buffer.shape[i] !=
			        static_cast<ssize_t>(dims[buffer.ndim == 4 ? i : i + 1]))
			    {
				    throw std::invalid_argument(
				        "The buffer shape does not match with the image "
				        "parameters");
			    }
		    }
		    static_cast<Array4DAlias<float>&>(self.getData())
		        .bind(reinterpret_cast<float*>(buffer.ptr), dims[0], dims[1],
		              dims[2], dims[3]);
	    },
	    py::arg("numpy_data"));

	auto c_owned = py::class_<ImageOwned, Image>(m, "ImageOwned");
	c_owned.def(py::init<const ImageParams&>(), py::arg("img_params"));
	c_owned.def(py::init<const ImageParams&, std::string>(),
	            py::arg("img_params"), py::arg("filename"));
	c_owned.def(py::init<std::string>(), py::arg("filename"));
	c_owned.def("allocate", &ImageOwned::allocate);
	c_owned.def("readFromFile", &ImageOwned::readFromFile, py::arg("filename"));
}
}  // namespace yrt
