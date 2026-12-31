/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/LORMotion.hpp"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_lormotion(py::module& m)
{
	auto c = py::class_<LORMotion, std::shared_ptr<LORMotion>>(m, "LORMotion");

	c.def(py::init<const std::string&>(), py::arg("filename"));
	c.def(py::init<size_t>(), py::arg("numFrames"));

	c.def("getTransform", &LORMotion::getTransform, "frame"_a);
	c.def("getStartingTimestamp", &LORMotion::getStartingTimestamp_safe,
	      "frame"_a);
	c.def("setTransform", &LORMotion::setTransform_safe, "frame"_a,
	      "transform"_a);
	c.def("setStartingTimestamp", &LORMotion::setStartingTimestamp_safe,
	      "frame"_a, "timestamp"_a);
	c.def("getDuration", &LORMotion::getDuration, "frame"_a);
	c.def("getError", &LORMotion::getError_safe, "frame"_a);
	c.def("setError", &LORMotion::setError_safe, "frame"_a, "error"_a);
	c.def("getNumFrames", &LORMotion::getNumFrames);
	c.def("readFromFile", &LORMotion::readFromFile, "filename"_a);
	c.def("writeToFile", &LORMotion::writeToFile, "filename"_a);
	c.def("getTotalDuration", &LORMotion::getTotalDuration);
}
}  // namespace yrt
