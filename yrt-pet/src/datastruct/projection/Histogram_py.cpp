/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/Histogram.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_histogram(py::module& m)
{
	auto c = py::class_<Histogram, ProjectionData>(m, "Histogram");
	c.def("getProjectionValueFromHistogramBin",
	      &Histogram::getProjectionValueFromHistogramBin, "histo_bin_id"_a);
}
}  // namespace yrt
