/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/Variable.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_variable(py::module& m)
{
	// Variable is added here because the class is empty
	auto c = py::class_<Variable>(m, "Variable");
}
}  // namespace yrt
