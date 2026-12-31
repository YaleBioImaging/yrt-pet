/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/BinLoader.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_binloader(py::module& m)
{
	auto c = py::class_<BinLoader>(m, "BinLoader");
	c.def(py::init<const std::vector<Constraint*>&,
	               const std::set<ProjectionPropertyType>&>(),
	      "contraints"_a, "proj_properties"_a);
	c.def("allocate", &BinLoader::allocate, "num_elements_properties"_a);
	c.def("isAllocated", &BinLoader::isAllocated);
	c.def("clearConstraints", &BinLoader::clearConstraints);
	c.def("collectFromBins", &BinLoader::collectFromBins, "proj_data"_a,
	      "bin_iter"_a, "memset_on_invalid"_a);
	c.def("verifyConstraints", &BinLoader::verifyConstraints, "row"_a);
	c.def("collectInfo", &BinLoader::collectInfo, "bin"_a, "proj_idx"_a,
	      "cons_idx"_a, "proj_data"_a, "collect_flags"_a);
	c.def("getProjectionPropertiesSize",
	      &BinLoader::getProjectionPropertiesSize);
}
}  // namespace yrt
