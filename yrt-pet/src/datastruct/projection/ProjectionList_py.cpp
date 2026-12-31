/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ProjectionList.hpp"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_projectionlist(pybind11::module& m)
{
	auto c = pybind11::class_<ProjectionList, ProjectionData>(
	    m, "ProjectionList", py::buffer_protocol());
	c.def_buffer(
	    [](ProjectionList& self) -> py::buffer_info
	    {
		    Array1DBase<float>* d = self.getProjectionsArrayRef();
		    return py::buffer_info(d->getRawPointer(), sizeof(float),
		                           py::format_descriptor<float>::format(), 1,
		                           d->getDims(), d->getStrides());
	    });

	auto c_owned = pybind11::class_<ProjectionListOwned, ProjectionList>(
	    m, "ProjectionListOwned");
	c_owned.def(pybind11::init<ProjectionData*>(), py::arg("projectionData"));
	c_owned.def("allocate", &ProjectionListOwned::allocate);

	auto c_alias = pybind11::class_<ProjectionListAlias, ProjectionList>(
	    m, "ProjectionListAlias");
	c_alias.def(pybind11::init<ProjectionData*>(), py::arg("projectionData"));
	c_alias.def(
	    "bind",
	    [](ProjectionListAlias& self, pybind11::buffer& projs_in)
	    {
		    pybind11::buffer_info buffer = projs_in.request();
		    if (buffer.ndim != 1)
		    {
			    throw std::runtime_error(
			        "The buffer given has the wrong dimensions");
		    }
		    if (buffer.format != py::format_descriptor<float>::format())
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have a float32 format");
		    }
		    if (buffer.size !=
		        static_cast<ssize_t>(self.getReference()->count()))
		    {
			    throw std::invalid_argument("The buffer shape does not match "
			                                "with the projection data count "
			                                "count()");
		    }
		    reinterpret_cast<Array1DAlias<float>*>(
		        self.getProjectionsArrayRef())
		        ->bind(reinterpret_cast<float*>(buffer.ptr), buffer.size);
	    });
}
}  // namespace yrt
