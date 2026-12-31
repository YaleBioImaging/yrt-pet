/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ListModeLUTDOI.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{

template <typename T>
static Array1DAlias<T> numpyArrayToAlias(py::array_t<T, py::array::c_style>* arr)
{
	ASSERT_MSG(arr != nullptr, "The given numpy array is null");
	const py::buffer_info buffer = arr->request();
	ASSERT_MSG(buffer.ndim == 1, "The given numpy array has to be 1-dimensional");
	Array1DAlias<T> alias;
	alias.bind(reinterpret_cast<T*>(buffer.ptr), buffer.shape[0]);
	return alias;
}

void py_setup_listmodelutdoi(py::module& m)
{
	auto c = py::class_<ListModeLUTDOI, ListModeLUT>(m, "ListModeLUTDOI");

	c.def("writeToFile", &ListModeLUTDOI::writeToFile);

	auto c_alias = py::class_<ListModeLUTDOIAlias, ListModeLUTDOI>(
	    m, "ListModeLUTDOIAlias");
	c_alias.def(py::init<const Scanner&, bool, bool, int>(), "scanner"_a,
	            "flag_tof"_a = false, "flag_randoms"_a = false,
	            "num_layers"_a = 256);

	c_alias.def(
	    "bind",
	    [](ListModeLUTDOIAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s,
	       pybind11::array_t<unsigned char, pybind11::array::c_style>* doi1,
	       pybind11::array_t<unsigned char, pybind11::array::c_style>* doi2,
	       pybind11::array_t<float, pybind11::array::c_style>* tofs,
	       pybind11::array_t<float, pybind11::array::c_style>* randoms)
	    {
		    Array1DAlias<timestamp_t> tsAlias = numpyArrayToAlias(ts);
		    Array1DAlias<det_id_t> d1Alias = numpyArrayToAlias(d1s);
		    Array1DAlias<det_id_t> d2Alias = numpyArrayToAlias(d2s);
		    Array1DAlias<unsigned char> doi1Alias = numpyArrayToAlias(doi1);
		    Array1DAlias<unsigned char> doi2Alias = numpyArrayToAlias(doi2);
		    Array1DAlias<float>* tofAliasPtr = nullptr;
		    Array1DAlias<float> tofAlias;
		    if (tofs != nullptr)
		    {
			    tofAlias = numpyArrayToAlias(tofs);
			    tofAliasPtr = &tofAlias;
		    }
		    Array1DAlias<float>* randomsAliasPtr = nullptr;
		    Array1DAlias<float> randomsAlias;
		    if (randoms != nullptr)
		    {
			    randomsAlias = numpyArrayToAlias(randoms);
			    randomsAliasPtr = &randomsAlias;
		    }
		    self.bind(&tsAlias, &d1Alias, &d2Alias, &doi1Alias, &doi2Alias,
		              tofAliasPtr, randomsAliasPtr);
	    },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a, "doi1"_a,
	    "doi2"_a, "tof_ps"_a = nullptr, "randoms"_a = nullptr);


	auto c_owned = py::class_<ListModeLUTDOIOwned, ListModeLUTDOI>(
	    m, "ListModeLUTDOIOwned");
	c_owned.def(py::init<const Scanner&, bool, bool, int>(), "scanner"_a,
	            "flag_tof"_a = false, "flag_randoms"_a = false,
	            "num_layers"_a = 256);
	c_owned.def(py::init<const Scanner&, std::string, bool, bool, int>(),
	            "scanner"_a, "listMode_fname"_a, "flag_tof"_a = false,
	            "flag_randoms"_a = false, "num_layers"_a = 256);
	c_owned.def("readFromFile", &ListModeLUTDOIOwned::readFromFile);
	c_owned.def("readFromFileBound", &ListModeLUTDOIOwned::readFromFileBound);
	c_owned.def("allocate", &ListModeLUTDOIOwned::allocate);
}
}  // namespace yrt
