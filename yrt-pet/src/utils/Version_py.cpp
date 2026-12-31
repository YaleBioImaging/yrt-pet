/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/Version.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace py::literals;

namespace yrt
{
void py_setup_version(py::module& m)
{
	auto c = py::class_<version::VersionStruct>(m, "VersionStruct");
	c.def(py::init<>());
	c.def(py::init<int, int, int, std::string, bool>(), "major"_a, "minor"_a,
	      "patch"_a, "hash"_a, "isDirty"_a = false);
	c.def_readonly("major", &version::VersionStruct::major);
	c.def_readonly("minor", &version::VersionStruct::minor);
	c.def_readonly("patch", &version::VersionStruct::patch);
	c.def_readonly("hash", &version::VersionStruct::hash);
	c.def_readonly("isDirty", &version::VersionStruct::isDirty);
	c.def("__str__", &version::encodeVersion);
	c.def("__repr__", &version::encodeVersion);
	c.def("__eq__", &version::VersionStruct::operator==);
	c.def("__gt__", &version::VersionStruct::operator>);
	c.def("__lt__", &version::VersionStruct::operator<);
	c.def("__ge__", &version::VersionStruct::operator>=);
	c.def("__le__", &version::VersionStruct::operator<=);

	auto cs =
	    py::class_<version::SimpleVersionStruct>(m, "SimpleVersionStruct");
	cs.def(py::init<>());
	cs.def(py::init<int, int>(), "major"_a, "minor"_a);
	cs.def_readonly("major", &version::SimpleVersionStruct::major);
	cs.def_readonly("minor", &version::SimpleVersionStruct::minor);
	cs.def("__str__", &version::encodeVersionSimple);
	cs.def("__repr__", &version::encodeVersionSimple);
	cs.def("__eq__", &version::SimpleVersionStruct::operator==);
	cs.def("__gt__", &version::SimpleVersionStruct::operator>);
	cs.def("__lt__", &version::SimpleVersionStruct::operator<);
	cs.def("__ge__", &version::SimpleVersionStruct::operator>=);
	cs.def("__le__", &version::SimpleVersionStruct::operator<=);

	m.def("getVersionString", &version::getVersionString);
	m.def("getGitHash", &version::getGitHash);
	m.def("isDirty", &version::isDirty);
	m.def("printVersion", &version::printVersion);
	m.def("getVersion", &version::getVersion);
	m.def("decodeVersion", &version::decodeVersion);
	m.def("encodeVersion", &version::encodeVersion);
	m.def("decodeVersionSimple", &version::decodeVersionSimple);
	m.def("encodeVersion", &version::encodeVersion);
}
}  // namespace yrt
