/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/recon/OSEM.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_osem(pybind11::module& m)
{
	py::enum_<ImagePSFMode>(m, "ImagePSFMode")
	    .value("UNIFORM", ImagePSFMode::UNIFORM)
	    .value("VARIANT", ImagePSFMode::VARIANT)
	    .export_values();

	auto c = py::class_<OSEM>(m, "OSEM");

	// This returns a python list of the sensitivity images
	c.def(
	    "generateSensitivityImages",
	    [](OSEM& self, const std::string& out_fname,
	       bool saveToMemory) -> py::list
	    {
		    py::list pySensImagesList;
		    if (!saveToMemory)
		    {
			    self.generateSensitivityImages(out_fname);
			    return pySensImagesList;
		    }

		    std::vector<std::unique_ptr<Image>> sensImages;
		    self.generateSensitivityImages(sensImages, out_fname);
		    for (size_t i = 0; i < sensImages.size(); i++)
		    {
			    pySensImagesList.append(std::move(sensImages[i]));
		    }
		    return pySensImagesList;
	    },
	    "out_fname"_a = "", "save_to_memory"_a = true);
	c.def("getExpectedSensImagesAmount", &OSEM::getExpectedSensImagesAmount);

	c.def("setSensitivityImage", &OSEM::setSensitivityImage, "sens_image"_a,
	      "subset"_a = 0);
	c.def(
	    "setSensitivityImages",
	    [](OSEM& self, const py::list& pySensImgList)
	    {
		    std::vector<Image*> sensImages_raw;
		    sensImages_raw.reserve(pySensImgList.size());
		    for (size_t i = 0; i < pySensImgList.size(); i++)
		    {
			    sensImages_raw.push_back(pySensImgList[i].cast<Image*>());
		    }
		    self.setSensitivityImages(sensImages_raw);
	    },
	    "sens_images"_a);

	c.def("reconstruct", &OSEM::reconstruct, "out_fname"_a = "");
	c.def("getSummary", &OSEM::getSummary);

	c.def("setSensitivityHistogram", &OSEM::setSensitivityHistogram,
	      "sens_his"_a);
	c.def("getSensitivityHistogram", &OSEM::getSensitivityHistogram);
	c.def("setGlobalScalingFactor", &OSEM::setGlobalScalingFactor,
	      "global_scale"_a);
	c.def("setInvertSensitivity", &OSEM::setInvertSensitivity,
	      "invert"_a = true);
	c.def("getDataInput", &OSEM::getDataInput);
	c.def("setDataInput", &OSEM::setDataInput, "proj_data"_a);
	c.def("addTOF", &OSEM::addTOF, "tof_width_ps"_a, "tof_num_std"_a);
	c.def("setNumRays", &OSEM::setNumRays, "num_rays"_a);
	c.def("addProjPSF", &OSEM::addProjPSF, "proj_psf_fname"_a);

	c.def("addImagePSF",
	      static_cast<void (OSEM::*)(const std::string& p_imagePsf_fname,
	                                 ImagePSFMode p_imagePSFMode)>(
	          &OSEM::addImagePSF),
	      "image_psf_fname"_a, "image_psf_mode"_a = ImagePSFMode::UNIFORM);
	c.def("addUniformGaussianImagePSFFromFWHM",
	      &OSEM::addUniformGaussianImagePSFFromFWHM, "fwhm_x"_a, "fwhm_y"_a,
	      "fwhm_z"_a, "kernel_size_x"_a, "kernel_size_y"_a, "kernel_size_z"_a);
	c.def("addUniformGaussianImagePSFFromSigma",
	      &OSEM::addUniformGaussianImagePSFFromSigma, "sigma_x"_a, "sigma_y"_a,
	      "sigma_z"_a, "kernel_size_x"_a, "kernel_size_y"_a, "kernel_size_z"_a);
	c.def(
	    "addUniformGaussianImagePSFFromFWHM",
	    [](OSEM& self, float fwhmX, float fwhmY, float fwhmZ)
	    {
		    self.addUniformGaussianImagePSFFromFWHM(fwhmX, fwhmY, fwhmZ,
		                                            nullptr, nullptr, nullptr);
	    },
	    "fwhm_x"_a, "fwhm_y"_a, "fwhm_z"_a);
	c.def(
	    "addUniformGaussianImagePSFFromSigma",
	    [](OSEM& self, float sigmaX, float sigmaY, float sigmaZ)
	    {
		    self.addUniformGaussianImagePSFFromSigma(sigmaX, sigmaY, sigmaZ,
		                                             nullptr, nullptr, nullptr);
	    },
	    "sigma_x"_a, "sigma_y"_a, "sigma_z"_a);

	c.def("setSaveIterRanges", &OSEM::setSaveIterRanges, "range_list"_a,
	      "path"_a);
	c.def("setListModeEnabled", &OSEM::setListModeEnabled, "enabled"_a);
	c.def("isListModeEnabled", &OSEM::isListModeEnabled);
	c.def("setProjector",
	      static_cast<void (OSEM::*)(const std::string& projectorName)>(
	          &OSEM::setProjector),
	      "projector_name"_a);
	c.def("setProjector",
	      static_cast<void (OSEM::*)(ProjectorType projectorType)>(
	          &OSEM::setProjector),
	      "projector_name"_a);
	c.def("hasImagePSF", &OSEM::hasImagePSF);
	c.def("setImageParams", &OSEM::setImageParams, "params"_a);
	c.def("getImageParams", &OSEM::getImageParams);
	c.def("getImageParamsForSensImgGen", &OSEM::getImageParamsForSensImgGen);
	c.def("setRandomsHistogram", &OSEM::setRandomsHistogram, "randoms_his"_a);
	c.def("setScatterHistogram", &OSEM::setScatterHistogram, "scatter_his"_a);
	c.def("setAttenuationImage", &OSEM::setAttenuationImage, "att_image"_a);
	c.def("setACFHistogram", &OSEM::setACFHistogram, "acf_his"_a);
	c.def("setHardwareAttenuationImage", &OSEM::setHardwareAttenuationImage,
	      "att_hardware"_a);
	c.def("setHardwareACFHistogram", &OSEM::setHardwareACFHistogram,
	      "acf_hardware_his"_a);
	c.def("setInVivoAttenuationImage", &OSEM::setInVivoAttenuationImage,
	      "att_invivo"_a);
	c.def("setInVivoACFHistogram", &OSEM::setInVivoACFHistogram,
	      "acf_invivo_his"_a);
	c.def("setProjectorUpdaterType", &OSEM::setProjectorUpdaterType,
	      py::arg("projector_updater_type"));
	c.def("setInitialEstimate", &OSEM::setInitialEstimate,
	      "initial_estimate"_a);
	c.def("setMaskImage", &OSEM::setMaskImage, "mask_image"_a);

	// New projParams getters and setters
	c.def("getProjectorParams", &OSEM::getProjectorParams,
	      py::return_value_policy::reference_internal);
	c.def("getProjectorUpdaterType", &OSEM::getProjectorUpdaterType);

	c.def_readwrite("num_MLEM_iterations", &OSEM::num_MLEM_iterations);
	c.def_readwrite("num_OSEM_subsets", &OSEM::num_OSEM_subsets);
	c.def_readwrite("hardThreshold", &OSEM::hardThreshold);
	c.def_readwrite("denomThreshold", &OSEM::denomThreshold);
}
}  // namespace yrt
