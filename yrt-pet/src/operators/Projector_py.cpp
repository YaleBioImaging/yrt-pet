/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/Projector.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_projector(py::module& m)
{
	auto c = py::class_<Projector>(m, "Projector");

	c.def_static("create", &Projector::create, "proj_params"_a);

	c.def("getProjectionPropertyTypes", &Projector::getProjectionPropertyTypes);

	c.def("addTOF", &Projector::addTOF, "tof_width_ps"_a, "tof_num_std"_a);
	c.def("addProjPSF", &Projector::addProjPSF, "proj_psf_fname"_a);

	c.def("getTOFHelper", &Projector::getTOFHelper,
	      py::return_value_policy::reference_internal);
	c.def("getProjectionPsfManager", &Projector::getProjectionPsfManager,
	      py::return_value_policy::reference_internal);
}
}  // namespace yrt
