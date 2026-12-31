/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/ProjectorDD.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{

void py_setup_projectordd(py::module& m)
{
	auto c = py::class_<ProjectorDD, Projector>(m, "ProjectorDD");
	c.def(py::init<const ProjectorParams&>(), "proj_params"_a);
	c.def(
	    "forwardProjection",
	    [](const ProjectorDD& self, const Image* in_image, const Line3D& lor,
	       const Vector3D& n1, const Vector3D& n2, frame_t dynamicFrame,
	       const TimeOfFlightHelper* tofHelper, float tofValue) -> float
	    {
		    return self.forwardProjection(in_image, lor, n1, n2, 0,
		                                  dynamicFrame, tofHelper, tofValue,
		                                  nullptr);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("n1"), py::arg("n2"),
	    py::arg("dynamicFrame") = 0, py::arg("tofHelper") = nullptr,
	    py::arg("tofValue") = 0.0f);
	c.def(
	    "backProjection",
	    [](const ProjectorDD& self, Image* in_image, const Line3D& lor,
	       const Vector3D& n1, const Vector3D& n2, float proj_value,
	       frame_t dynamicFrame, const TimeOfFlightHelper* tofHelper,
	       float tofValue)
	    {
		    self.backProjection(in_image, lor, n1, n2, proj_value, 0,
		                        dynamicFrame, tofHelper, tofValue, nullptr);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("n1"), py::arg("n2"),
	    py::arg("proj_value"), py::arg("dynamicFrame") = 0,
	    py::arg("tofHelper") = nullptr, py::arg("tofValue") = 0.0f);

	c.def_static("getOverlap", &ProjectorDD::getOverlap);
}
}  // namespace yrt
