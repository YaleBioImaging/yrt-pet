/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorVarPsf.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_operatorvarpsf(py::module& m)
{
	auto c = py::class_<OperatorVarPsf, Operator>(m, "OperatorVarPsf");
	c.def(py::init<const ImageParams&>());
	c.def(py::init<const std::string&, const ImageParams&>(),
	      py::arg("fname"), py::arg("image_params"));
	c.def("readFromFile", &OperatorVarPsf::readFromFile, py::arg("fname"),
	      "Read the variant PSF from CSV LUT");
	c.def(
	    "applyA", [](OperatorVarPsf& self, const Image* img_in, Image* img_out)
	    { self.applyA(img_in, img_out); }, py::arg("img_in"),
	    py::arg("img_out"));
	c.def(
	    "applyAH", [](OperatorVarPsf& self, const Image* img_in, Image* img_out)
	    { self.applyAH(img_in, img_out); }, py::arg("img_in"),
	    py::arg("img_out"));
}
}  // namespace yrt
