/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorVarPsfDevice.cuh"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_operatorvarpsfdevice(py::module& m)
{
	auto c = py::class_<OperatorVarPsfDevice, OperatorVarPsf>(
	    m, "OperatorVarPsfDevice");
	c.def(py::init<const ImageParams&>());
	c.def(py::init(
	          [](const std::string& fname, const ImageParams& imageParams)
	          {
		          return std::make_unique<OperatorVarPsfDevice>(
		              fname, imageParams, nullptr);
	          }),
	      py::arg("fname"), py::arg("image_params"));
	c.def("readFromFile", &OperatorVarPsf::readFromFile, py::arg("fname"),
	      "Read the variant PSF from CSV LUT");
	c.def("copyVarPsfToDevice", &OperatorVarPsfDevice::copyVarPsfToDevice,
	      py::arg("synchronize") = true, "Upload the PSF kernels to the GPU");
	c.def(
	    "applyA",
	    [](OperatorVarPsfDevice& self, const Image* img_in, Image* img_out)
	    { self.applyA(img_in, img_out); }, py::arg("img_in"),
	    py::arg("img_out"),
	    "Apply the forward variable PSF operator on host images");
	c.def(
	    "applyAH",
	    [](OperatorVarPsfDevice& self, const Image* img_in, Image* img_out)
	    { self.applyAH(img_in, img_out); }, py::arg("img_in"),
	    py::arg("img_out"),
	    "Apply the adjoint variable PSF operator on host images");
	c.def(
	    "applyA",
	    [](OperatorVarPsfDevice& self, const ImageDevice* img_in,
	       ImageDevice* img_out) { self.applyA(img_in, img_out); },
	    py::arg("img_in"), py::arg("img_out"),
	    "Apply the forward variable PSF operator on device images");
	c.def(
	    "applyAH",
	    [](OperatorVarPsfDevice& self, const ImageDevice* img_in,
	       ImageDevice* img_out) { self.applyAH(img_in, img_out); },
	    py::arg("img_in"), py::arg("img_out"),
	    "Apply the adjoint variable PSF operator on device images");
}
}  // namespace yrt
