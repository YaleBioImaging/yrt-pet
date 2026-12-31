/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/UniformHistogram.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_uniformhistogram(py::module& m)
{
	auto c = py::class_<UniformHistogram, Histogram3D>(m, "UniformHistogram");
	c.def(py::init<const Scanner&, float>(), py::arg("scanner"),
	      py::arg("value") = 1.0f);
}
}  // namespace yrt
