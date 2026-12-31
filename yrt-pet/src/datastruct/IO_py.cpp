/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/IO.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_io(py::module& m)
{
	m.def("openProjectionData", &io::openProjectionData, "input_fname"_a,
	      "input_format"_a, "scanner"_a, "plugin_options"_a);
	m.def("getProjector", io::getProjector, "projector_name"_a);
	m.def("possibleFormats", io::possibleFormats);
}
}  // namespace yrt
