/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/LREM_CPU.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_lrem_cpu(pybind11::module& m)
{
	auto c = py::class_<LREM_CPU, LREM, OSEM_CPU>(m, "LREM_CPU");
}
}  // namespace yrt
