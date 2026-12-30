/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ListModeLUTDOI.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_listmodelutdoi(py::module& m)
{
	auto c = py::class_<ListModeLUTDOI, ListModeLUT>(m, "ListModeLUTDOI");

	c.def("writeToFile", &ListModeLUTDOI::writeToFile);

	auto c_alias = py::class_<ListModeLUTDOIAlias, ListModeLUTDOI>(
	    m, "ListModeLUTDOIAlias");
	c_alias.def(py::init<const Scanner&, bool, bool, int>(), "scanner"_a,
	            "flag_tof"_a = false, "flag_randoms"_a = false,
	            "num_layers"_a = 256);

	c_alias.def("bind",
	            static_cast<void (ListModeLUTDOIAlias::*)(
	                pybind11::array_t<timestamp_t, pybind11::array::c_style>*,
	                pybind11::array_t<det_id_t, pybind11::array::c_style>*,
	                pybind11::array_t<det_id_t, pybind11::array::c_style>*,
	                pybind11::array_t<unsigned char, pybind11::array::c_style>*,
	                pybind11::array_t<unsigned char, pybind11::array::c_style>*,
	                pybind11::array_t<float, pybind11::array::c_style>*,
	                pybind11::array_t<float, pybind11::array::c_style>*)>(
	                &ListModeLUTDOIAlias::bind),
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

void ListModeLUTDOIAlias::bind(
    pybind11::array_t<timestamp_t, pybind11::array::c_style>* pp_timestamps,
    pybind11::array_t<det_id_t, pybind11::array::c_style>* pp_detectorIds1,
    pybind11::array_t<det_id_t, pybind11::array::c_style>* pp_detectorIds2,
    pybind11::array_t<unsigned char, pybind11::array::c_style>* pp_doi1,
    pybind11::array_t<unsigned char, pybind11::array::c_style>* pp_doi2,
    pybind11::array_t<float, pybind11::array::c_style>* pp_tof_ps,
    pybind11::array_t<float, pybind11::array::c_style>* pp_randoms)
{

	ssize_t count = 0;
	ASSERT_MSG(pp_timestamps != nullptr, "The timestamps array is null");
	const pybind11::buffer_info buffer1 = pp_timestamps->request();
	ASSERT_MSG(buffer1.ndim == 1,
	           "The timestamps array has to be 1-dimensional");
	ASSERT_MSG(buffer1.shape[0] > 0, "Timestamps array is empty");
	static_cast<Array1DAlias<timestamp_t>*>(mp_timestamps.get())
	    ->bind(reinterpret_cast<timestamp_t*>(buffer1.ptr), buffer1.shape[0]);
	count = buffer1.shape[0];

	ASSERT_MSG(pp_detectorIds1 != nullptr, "The detector_ids1 array is null");
	const pybind11::buffer_info buffer2 = pp_detectorIds1->request();
	ASSERT_MSG(buffer2.ndim == 1,
	           "The detector_ids1 array has to be 1-dimensional");
	ASSERT_MSG(
	    buffer2.shape[0] == count,
	    "detector_ids1 array is not of coherent size with the other arrays");
	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId1.get())
	    ->bind(reinterpret_cast<det_id_t*>(buffer2.ptr), buffer2.shape[0]);

	ASSERT_MSG(pp_detectorIds2 != nullptr, "The detector_ids2 array is null");
	const pybind11::buffer_info buffer3 = pp_detectorIds2->request();
	ASSERT_MSG(buffer3.ndim == 1,
	           "The detector_ids2 array has to be 1-dimensional");
	ASSERT_MSG(
	    buffer3.shape[0] == count,
	    "detector_ids2 array is not of coherent size with the other arrays");
	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId2.get())
	    ->bind(reinterpret_cast<det_id_t*>(buffer3.ptr), buffer3.shape[0]);

	// To avoid code duplication:
	using doi_pair_t =
	    std::pair<py::array_t<unsigned char, py::array::c_style>*,
	              Array1DBase<unsigned char>*>;
	std::array<doi_pair_t, 2> doiPairs;
	doiPairs[0] = {pp_doi1, mp_doi1.get()};
	doiPairs[1] = {pp_doi2, mp_doi2.get()};
	for (auto doiPair : doiPairs)
	{
		auto [pp_doi, mp_doi] = doiPair;
		ASSERT_MSG(pp_doi != nullptr, "The DOI array is null");
		const pybind11::buffer_info buffer = pp_doi->request();
		ASSERT_MSG(buffer.ndim == 1, "The DOI array has to be 1-dimensional");
		ASSERT_MSG(buffer.shape[0] == count,
		           "DOI array is not of coherent size with the other arrays");
		static_cast<Array1DAlias<unsigned char>*>(mp_doi)->bind(
		    reinterpret_cast<unsigned char*>(buffer.ptr), buffer.shape[0]);
	}

	if (pp_tof_ps != nullptr)
	{
		ASSERT_MSG(hasTOF(),
		           "The ListMode was not created with flag_tof at true");
		pybind11::buffer_info buffer = pp_tof_ps->request();
		ASSERT_MSG(buffer.ndim == 1, "The TOF array has to be 1-dimensional");
		ASSERT_MSG(buffer.shape[0] == count,
		           "TOF array is not of coherent size with the other arrays");
		static_cast<Array1DAlias<float>*>(mp_tof_ps.get())
		    ->bind(reinterpret_cast<float*>(buffer.ptr), buffer.shape[0]);
	}

	if (pp_randoms != nullptr)
	{
		ASSERT_MSG(hasRandomsEstimates(),
		           "The ListMode was not created with flag_tof at true");
		pybind11::buffer_info buffer = pp_randoms->request();
		ASSERT_MSG(buffer.ndim == 1,
		           "The randoms estimates array has to be 1-dimensional");
		ASSERT_MSG(buffer.shape[0] == count,
		           "randoms estimates array is not of coherent size with the "
		           "other arrays");
		static_cast<Array1DAlias<float>*>(mp_randoms.get())
		    ->bind(reinterpret_cast<float*>(buffer.ptr), buffer.shape[0]);
	}
}
}  // namespace yrt
