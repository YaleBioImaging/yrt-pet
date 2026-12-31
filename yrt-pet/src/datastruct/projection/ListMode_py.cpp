/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ListMode.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_listmode(py::module& m)
{
	auto c = py::class_<ListMode, ProjectionData>(m, "ListMode");
	c.def("addLORMotion",
	      static_cast<void (ListMode::*)(const std::string& lorMotion_fname)>(
	          &ListMode::addLORMotion),
	      "lorMotion_fname"_a);
	c.def("addLORMotion",
	      static_cast<void (ListMode::*)(
	          const std::shared_ptr<LORMotion>& pp_lorMotion)>(
	          &ListMode::addLORMotion),
	      "lorMotion_fname"_a);

	c.def("addDynamicFraming",
	      py::overload_cast<const std::shared_ptr<DynamicFraming>&>(
	          &ListMode::addDynamicFraming),
	      "framing"_a);

	c.def("getLORMotion", &ListMode::getLORMotion);
	c.def("getDynamicFraming", &ListMode::getDynamicFraming);
	c.def("getRandomsTimeWindow", &ListMode::getRandomsTimeWindow);
	c.def("getSinglesRate", &ListMode::getSinglesRate);
}
}  // namespace yrt
