/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/ProjectorSiddon.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_projectorsiddon(py::module& m)
{
	auto c = py::class_<ProjectorSiddon, Projector>(m, "ProjectorSiddon");
	c.def(py::init<const ProjectorParams&>(), "proj_params"_a);
	c.def("setNumRays", &ProjectorSiddon::setNumRays, "num_rays"_a);
	c.def("getNumRays", &ProjectorSiddon::getNumRays);
	c.def(
	    "forwardProjection",
	    [](const ProjectorSiddon& self, const Image* in_image,
	       const Line3D& lor, const Vector3D& n1, const Vector3D& n2,
	       const int tid, frame_t dynamicFrame,
	       const TimeOfFlightHelper* tofHelper, float tofValue) -> float
	    {
		    return self.forwardProjection(in_image, lor, n1, n2, tid,
		                                  dynamicFrame, tofHelper, tofValue);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("n1"), py::arg("n2"),
	    py::arg("tid") = 0, py::arg("dynamic_frame") = 0,
	    py::arg("tof_helper") = nullptr, py::arg("tof_value") = 0.0f);
	c.def(
	    "backProjection",
	    [](const ProjectorSiddon& self, Image* in_image, const Line3D& lor,
	       const Vector3D& n1, const Vector3D& n2, float proj_value, int tid,
	       frame_t dynamicFrame, const TimeOfFlightHelper* tofHelper,
	       float tofValue) -> void
	    {
		    self.backProjection(in_image, lor, n1, n2, proj_value, tid,
		                        dynamicFrame, tofHelper, tofValue);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("n1"), py::arg("n2"),
	    py::arg("proj_value"), py::arg("tid") = 0, py::arg("dynamic_frame") = 0,
	    py::arg("tof_helper") = nullptr, py::arg("tof_value") = 0.0f);
	c.def_static(
	    "singleBackProjection",
	    [](Image* in_image, const Line3D& lor, float projValue,
	       frame_t dynamicFrame, const TimeOfFlightHelper* tofHelper,
	       float tofValue) -> void
	    {
		    ProjectorSiddon::singleBackProjection(
		        in_image, lor, projValue, dynamicFrame, tofHelper, tofValue);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("proj_value"),
	    py::arg("dynamic_frame") = 0, py::arg("tof_helper") = nullptr,
	    py::arg("tof_value") = 0.0f);
	c.def_static(
	    "singleBackProjection",
	    [](Image* in_image, const Line3D& lor, float proj_value,
	       ProjectorUpdater* updater, frame_t dynamicFrame,
	       const TimeOfFlightHelper* tofHelper, float tofValue) -> void
	    {
		    ProjectorSiddon::singleBackProjection(in_image, lor, proj_value,
		                                          updater, dynamicFrame,
		                                          tofHelper, tofValue);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("proj_value"),
	    py::arg("updater"), py::arg("dynamic_frame") = 0,
	    py::arg("tof_helper") = nullptr, py::arg("tof_value") = 0.0f);
	c.def_static(
	    "singleForwardProjection",
	    [](const Image* in_image, const Line3D& lor, frame_t dynamicFrame,
	       const TimeOfFlightHelper* tofHelper, float tofValue) -> float
	    {
		    return ProjectorSiddon::singleForwardProjection(
		        in_image, lor, dynamicFrame, tofHelper, tofValue);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("dynamic_frame") = 0,
	    py::arg("tof_helper") = nullptr, py::arg("tof_value") = 0.0f);
	c.def_static(
	    "singleForwardProjection",
	    [](const Image* in_image, const Line3D& lor, ProjectorUpdater* updater,
	       frame_t dynamicFrame, const TimeOfFlightHelper* tofHelper,
	       float tofValue) -> float
	    {
		    return ProjectorSiddon::singleForwardProjection(
		        in_image, lor, updater, dynamicFrame, tofHelper, tofValue);
	    },
	    py::arg("in_image"), py::arg("lor"), py::arg("updater"),
	    py::arg("dynamic_frame"), py::arg("tof_helper") = nullptr,
	    py::arg("tof_value") = 0.0f);
}
}  // namespace yrt
