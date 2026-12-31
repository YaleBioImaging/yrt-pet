/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/BinFilter.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_binfilter(py::module& m)
{
	auto c = py::class_<BinFilter>(m, "BinFilter");
	c.def("clearConstraints", &BinFilter::clearConstraints);
	c.def("collectConstraintVariables", &BinFilter::collectConstraintVariables);

	c.def("getConstraintManager", &BinFilter::getConstraintManager);
	c.def("getPropertyManager", &BinFilter::getPropertyManager);
	c.def("getProjPropertyTypes", &BinFilter::getProjPropertyTypes);
}
}  // namespace yrt
