/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "../ArgumentReader.hpp"
#include "../PluginOptionsHelper.hpp"
#include "yrt-pet/datastruct/IO.hpp"
#include "yrt-pet/datastruct/projection/ListMode.hpp"
#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/ImageUtils.hpp"
#include "yrt-pet/utils/ImageUtilsDevice.cuh"
#include "yrt-pet/utils/ProgressDisplay.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"
#include "yrt-pet/utils/ReconstructionUtilsDevice.cuh"
#include "yrt-pet/utils/Timer.hpp"
#include "yrt-pet/utils/Tools.hpp"
#include "yrt-pet/utils/Version.hpp"

#include <cxxopts.hpp>
#include <iostream>

using namespace yrt;

void printTimingStatistics(const util::Timer& ioTimer,
                           const util::Timer& sensTimer,
                           const util::Timer& reconTimer)
{
	std::cout << "I/O time: " << ioTimer.getElapsedSeconds() << "s"
	          << std::endl;
	std::cout << "Sensitivity generation time: "
	          << sensTimer.getElapsedSeconds() << "s" << std::endl;
	std::cout << "Reconstruction time: " << reconTimer.getElapsedSeconds()
	          << "s" << std::endl;
}

void saveSummaryIfNeeded(const OSEM& osem, bool saveSummaryOption,
                         const std::string& out_fname)
{
	if (saveSummaryOption)
	{
		const std::string summary = osem.getSummary();

		// Replace extension and add suffix "_summary" to filename
		std::string summary_fname = util::replaceExtension(out_fname, "txt");
		summary_fname = util::addBeforeExtension(summary_fname, "_summary");

		// Save to file
		std::ofstream outfile(summary_fname);
		ASSERT_MSG(outfile.is_open(),
		           ("Error opening file \"" + summary_fname + "\"").c_str());
		outfile << summary << std::endl;
	}
}

void addImagePSFtoReconIfNeeded(OSEM& osem, const std::string& psf_fname,
                                const std::string& varpsf_fname)
{
	if (!osem.hasImagePSF())
	{
		if (!psf_fname.empty())
		{
			ASSERT_MSG(varpsf_fname.empty(),
			           "Got two different image PSF inputs");
			osem.addImagePSF(psf_fname, ImagePSFMode::UNIFORM);
		}
		else if (!varpsf_fname.empty())
		{
			osem.addImagePSF(varpsf_fname, ImagePSFMode::VARIANT);
		}
	}
}

int main(int argc, char** argv)
{
	try
	{
		io::ArgumentRegistry registry{};

		std::string coreGroup = "0. Core";
		std::string sensitivityGroup = "1. Sensitivity";
		std::string inputGroup = "2. Input";
		std::string reconstructionGroup = "3. Reconstruction";
		std::string attenuationGroup = "3.1 Attenuation correction";
		std::string projectorGroup = "4. Projector";

		registry.registerArgument("scanner", "Scanner parameters file", true,
		                          io::TypeOfArgument::STRING, "", coreGroup,
		                          "s");

		registry.registerArgument(
		    "params",
		    "Image parameters file. Note: If sensitivity image(s) are "
		    "provided, "
		    "the image parameters will be determined from them",
		    false, io::TypeOfArgument::STRING, "", coreGroup, "p");

		registry.registerArgument(
		    "sens_only",
		    "Only generate sensitivity image(s). Do not launch reconstruction",
		    false, io::TypeOfArgument::BOOL, false, coreGroup);

#if BUILD_CUDA
		registry.registerArgument("gpu", "Use GPU acceleration", false,
		                          io::TypeOfArgument::BOOL, false, coreGroup);
#endif
		registry.registerArgument("num_threads", "Number of threads to use",
		                          false, io::TypeOfArgument::INT, -1,
		                          coreGroup);

		registry.registerArgument("out", "Output image filename", false,
		                          io::TypeOfArgument::STRING, "", coreGroup,
		                          "o");

		registry.registerArgument(
		    "out_sens",
		    "Sensitivity image output filename (if it needs to be computed). "
		    "Leave blank to not save it",
		    false, io::TypeOfArgument::STRING, "", coreGroup);
		registry.registerArgument(
		    "save_summary",
		    "Enable this to save a summary file describing the sensitivity "
		    "image or reconstruction that was performed.",
		    false, io::TypeOfArgument::BOOL, false, coreGroup);

		// Sensitivity parameters
		registry.registerArgument(
		    "sens",
		    "Sensitivity image files (separated by a comma). Note: When the "
		    "input is a List-mode, one sensitivity image is required. When the "
		    "input is a histogram, one sensitivity image *per subset* is "
		    "required (Ordered by subset id)",
		    false, io::TypeOfArgument::VECTOR_OF_STRINGS,
		    std::vector<std::string>{}, sensitivityGroup);
		registry.registerArgument("sensitivity", "Sensitivity histogram file",
		                          false, io::TypeOfArgument::STRING, "",
		                          sensitivityGroup);
		registry.registerArgument(
		    "sensitivity_format",
		    "Sensitivity histogram format. Possible values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYHISTOGRAMS),
		    false, io::TypeOfArgument::STRING, "", sensitivityGroup);
		registry.registerArgument("invert_sensitivity",
		                          "Invert the sensitivity histogram values "
		                          "(sensitivity -> 1/sensitivity)",
		                          false, io::TypeOfArgument::BOOL, false,
		                          sensitivityGroup);
		registry.registerArgument("global_scale", "Global scaling factor",
		                          false, io::TypeOfArgument::FLOAT, 1.0f,
		                          sensitivityGroup);
		registry.registerArgument(
		    "move_sens", "Move the provided sensitivity image based on motion",
		    false, io::TypeOfArgument::BOOL, false, sensitivityGroup);
		registry.registerArgument("detmask",
		                          "Detector mask (will override the "
		                          "\"detMask\" member in the scanner's JSON)",
		                          false, io::TypeOfArgument::STRING, "",
		                          sensitivityGroup);

		// Input data parameters
		registry.registerArgument("input", "Input file", false,
		                          io::TypeOfArgument::STRING, "", inputGroup,
		                          "i");
		registry.registerArgument(
		    "format",
		    "Input file format. Possible values: " + io::possibleFormats(),
		    false, io::TypeOfArgument::STRING, "", inputGroup, "f");
		registry.registerArgument(
		    "lor_motion", "Motion CSV file for motion correction", false,
		    io::TypeOfArgument::STRING, "", inputGroup, "m");
		registry.registerArgument(
		    "dyn", "Dynamic framing file for dynamic reconstruction", false,
		    io::TypeOfArgument::STRING, "", inputGroup);

		// Reconstruction parameters
		registry.registerArgument(
		    "num_iterations", "Number of MLEM iterations (Default: 10)", false,
		    io::TypeOfArgument::INT, 10, reconstructionGroup);
		registry.registerArgument(
		    "num_subsets", "Number of OSEM subsets (Default: 1)", false,
		    io::TypeOfArgument::INT, 1, reconstructionGroup);
		registry.registerArgument(
		    "initial_estimate", "Initial image estimate for the MLEM", false,
		    io::TypeOfArgument::STRING, "", reconstructionGroup);
		registry.registerArgument(
		    "randoms", "Randoms estimate histogram filename", false,
		    io::TypeOfArgument::STRING, "", reconstructionGroup);
		registry.registerArgument(
		    "randoms_format",
		    "Randoms estimate histogram format. Possible values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYHISTOGRAMS),
		    false, io::TypeOfArgument::STRING, "", reconstructionGroup);
		registry.registerArgument(
		    "scatter", "Scatter estimate histogram filename", false,
		    io::TypeOfArgument::STRING, "", reconstructionGroup);
		registry.registerArgument(
		    "scatter_format",
		    "Scatter estimate histogram format. Possible values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYHISTOGRAMS),
		    false, io::TypeOfArgument::STRING, "", reconstructionGroup);
		registry.registerArgument("psf", "Image-space PSF kernel file", false,
		                          io::TypeOfArgument::STRING, "",
		                          reconstructionGroup);
		registry.registerArgument(
		    "varpsf", "Image-space Variant PSF look-up table file", false,
		    io::TypeOfArgument::STRING, "", reconstructionGroup);
		registry.registerArgument("hard_threshold", "Hard Threshold", false,
		                          io::TypeOfArgument::FLOAT,
		                          OSEM::DEFAULT_HARD_THRESHOLD,
		                          reconstructionGroup);
		registry.registerArgument(
		    "denom_threshold",
		    "Denominator threshold for the EM ratio calculation", false,
		    io::TypeOfArgument::FLOAT, OSEM::DEFAULT_DENOM_THRESHOLD,
		    reconstructionGroup);
		registry.registerArgument(
		    "save_iter_step",
		    "Increment into which to save MLEM iteration images", false,
		    io::TypeOfArgument::INT, 0, reconstructionGroup);
		registry.registerArgument(
		    "save_iter_ranges",
		    "List of iteration ranges to save MLEM iteration images", false,
		    io::TypeOfArgument::STRING, "", reconstructionGroup);

		registry.registerArgument(
		    "att", "Total attenuation image (in 1/cm) filename", false,
		    io::TypeOfArgument::STRING, "", attenuationGroup);
		registry.registerArgument(
		    "acf", "Total attenuation correction factors histogram filename",
		    false, io::TypeOfArgument::STRING, "", attenuationGroup);
		registry.registerArgument(
		    "acf_format",
		    "Total attenuation correction factors histogram format. Possible "
		    "values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYHISTOGRAMS),
		    false, io::TypeOfArgument::STRING, "", attenuationGroup);
		registry.registerArgument("att_invivo",
		                          "(Motion correction) In-vivo attenuation "
		                          "image filename",
		                          false, io::TypeOfArgument::STRING, "",
		                          attenuationGroup);
		registry.registerArgument("acf_invivo",
		                          "(Motion correction) In-vivo attenuation "
		                          "correction factors histogram filename",
		                          false, io::TypeOfArgument::STRING, "",
		                          attenuationGroup);
		registry.registerArgument(
		    "acf_invivo_format",
		    "(Motion correction) In-vivo attenuation correction factors "
		    "histogram format. Possible values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYHISTOGRAMS),
		    false, io::TypeOfArgument::STRING, "", attenuationGroup);
		registry.registerArgument(
		    "att_hardware",
		    "(Motion correction) Hardware attenuation image filename", false,
		    io::TypeOfArgument::STRING, "", attenuationGroup);
		registry.registerArgument(
		    "acf_hardware",
		    "(Motion correction) Hardware attenuation correction factors",
		    false, io::TypeOfArgument::STRING, "", attenuationGroup);
		registry.registerArgument(
		    "acf_hardware_format",
		    "(Motion correction) Hardware attenuation correction factors "
		    "histogram format. Possible values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYHISTOGRAMS),
		    false, io::TypeOfArgument::STRING, "", attenuationGroup);

		registry.registerArgument(
		    "projector",
		    "Projector to use, choices: Siddon (S), Distance-Driven (D). The "
		    "default projector is Siddon",
		    false, io::TypeOfArgument::STRING, "S", projectorGroup);
		registry.registerArgument(
		    "num_rays", "Number of rays to use (for Siddon projector only)",
		    false, io::TypeOfArgument::INT, 1, projectorGroup);
		registry.registerArgument(
		    "proj_psf",
		    "Projection-space PSF kernel file (for DD projector only)", false,
		    io::TypeOfArgument::STRING, "", projectorGroup);
		registry.registerArgument("tof_width_ps", "TOF width in picoseconds",
		                          false, io::TypeOfArgument::FLOAT, 0.0f,
		                          projectorGroup);
		registry.registerArgument("tof_n_std",
		                          "Number of standard deviations to consider "
		                          "for TOF's Gaussian curve. Default: 5",
		                          false, io::TypeOfArgument::INT, 5,
		                          projectorGroup);
		registry.registerArgument(
		    "tof_bin_width_ps",
		    "Width of a TOF bin of the data in picoseconds. When set, the TOF "
		    "weights are probabilities per TOF bin instead of densities per "
		    "mm, to match additive corrections given per TOF bin. Default: 0 "
		    "(per mm)",
		    false, io::TypeOfArgument::FLOAT, 0.0f, projectorGroup);

		plugin::addOptionsFromPlugins(registry,
		                              plugin::InputFormatsChoice::ALL);

		// Load configuration
		io::ArgumentReader config{registry, "Reconstruction executable"};

		if (!config.loadFromCommandLine(argc, argv))
		{
			// "--help" requested. Quit
			return 0;
		}

		if (!config.validate())
		{
			std::cerr
			    << "Invalid configuration. Please check required parameters."
			    << std::endl;
			return -1;
		}

		const bool sensOnly = config.getValue<bool>("sens_only");

		if (sensOnly && !config.getValue<bool>("move_sens"))
		{
			ASSERT_MSG(
			    config.getValue<std::vector<std::string>>("sens").empty(),
			    "Logic error: Sensitivity image generation was requested while "
			    "pre-existing sensitivity image(s) were provided.");
		}

#if BUILD_CUDA
		const bool useGPU = config.getValue<bool>("gpu");
#else
		const bool useGPU = false;
#endif

		const auto dataInputFormat = config.getValue<std::string>("format");
		const auto dataInputFilename = config.getValue<std::string>("input");
		ASSERT_MSG(dataInputFilename.empty() == dataInputFormat.empty(),
		           "Input data must come with a specified format");
		const auto out_fname = config.getValue<std::string>("out");
		const auto outSens_fname = config.getValue<std::string>("out_sens");
		const bool saveSummary = config.getValue<bool>("save_summary");

		if (!sensOnly)
		{
			ASSERT_MSG(!out_fname.empty(),
			           "Output reconstruction image filename unspecified.");
			ASSERT_MSG(!dataInputFilename.empty(), "Input data unspecified.");
			ASSERT_MSG(!dataInputFormat.empty(),
			           "No format specified for input data.");
		}

		util::Timer ioTimer, sensTimer, reconTimer;

		ioTimer.run();

		globals::setNumThreads(config.getValue<int>("num_threads"));
		std::cout << "Initializing scanner..." << std::endl;
		auto scanner =
		    std::make_unique<Scanner>(config.getValue<std::string>("scanner"));
		auto detMask_fname = config.getValue<std::string>("detmask");
		if (!detMask_fname.empty())
		{
			scanner->addMask(detMask_fname);
		}
		auto projectorType =
		    io::getProjector(config.getValue<std::string>("projector"));
		std::unique_ptr<OSEM> osem = util::createOSEM(*scanner, useGPU);

		float hardThreshold = config.getValue<float>("hard_threshold");
		float denomThreshold = config.getValue<float>("denom_threshold");
		float globalScale = config.getValue<float>("global_scale");
		auto sensImages_fname =
		    config.getValue<std::vector<std::string>>("sens");
		auto imgParams_fname = config.getValue<std::string>("params");

		osem->num_MLEM_iterations = config.getValue<int>("num_iterations");
		osem->num_OSEM_subsets = config.getValue<int>("num_subsets");
		osem->hardThreshold = hardThreshold;
		osem->denomThreshold = denomThreshold;
		osem->setProjector(projectorType);
		osem->setNumRays(config.getValue<int>("num_rays"));

		// To make sure the sensitivity image gets generated accordingly
		const bool useListMode =
		    !dataInputFormat.empty() && io::isFormatListMode(dataInputFormat);
		osem->setListModeEnabled(useListMode);

		// Total attenuation image
		std::unique_ptr<ImageOwned> attImg = nullptr;
		std::unique_ptr<ProjectionData> acfHisProjData = nullptr;
		if (!config.getValue<std::string>("acf").empty())
		{
			std::cout << "Reading ACF histogram..." << std::endl;
			ASSERT_MSG(!config.getValue<std::string>("acf_format").empty(),
			           "Unspecified format for ACF histogram.");
			ASSERT_MSG(!io::isFormatListMode(
			               config.getValue<std::string>("acf_format")),
			           "ACF has to be in a histogram format.");

			acfHisProjData = io::openProjectionData(
			    config.getValue<std::string>("acf"),
			    config.getValue<std::string>("acf_format"), *scanner,
			    config.getAllArguments());

			const auto* acfHis =
			    dynamic_cast<const Histogram*>(acfHisProjData.get());
			ASSERT(acfHis != nullptr);

			osem->setACFHistogram(acfHis);
		}
		else if (!config.getValue<std::string>("att").empty())
		{
			std::cout << "Reading attenuation image..." << std::endl;
			attImg = std::make_unique<ImageOwned>(
			    config.getValue<std::string>("att"));
			osem->setAttenuationImage(attImg.get());
		}

		// Hardware attenuation image
		std::unique_ptr<ImageOwned> hardwareAttImg = nullptr;
		std::unique_ptr<ProjectionData> hardwareAcfHisProjData = nullptr;
		if (!config.getValue<std::string>("acf_hardware").empty())
		{
			std::cout << "Reading hardware ACF histogram..." << std::endl;
			ASSERT_MSG(
			    !config.getValue<std::string>("acf_hardware_format").empty(),
			    "No format specified for hardware ACF histogram");
			ASSERT_MSG(!io::isFormatListMode(
			               config.getValue<std::string>("acf_hardware_format")),
			           "Hardware ACF has to be in a histogram format.");

			hardwareAcfHisProjData = io::openProjectionData(
			    config.getValue<std::string>("acf_hardware"),
			    config.getValue<std::string>("acf_hardware_format"), *scanner,
			    config.getAllArguments());

			const auto* hardwareAcfHis =
			    dynamic_cast<const Histogram*>(hardwareAcfHisProjData.get());
			ASSERT(hardwareAcfHis != nullptr);

			osem->setACFHistogram(hardwareAcfHis);
		}
		else if (!config.getValue<std::string>("att_hardware").empty())
		{
			std::cout << "Reading hardware attenuation image..." << std::endl;
			hardwareAttImg = std::make_unique<ImageOwned>(
			    config.getValue<std::string>("att_hardware"));
			osem->setHardwareAttenuationImage(hardwareAttImg.get());
		}

		// Set reconstruction image parameters
		if (!imgParams_fname.empty())
		{
			ImageParams imgParams{imgParams_fname};
			osem->setImageParams(imgParams);
		}

		// Projection-space PSF
		if (!config.getValue<std::string>("proj_psf").empty())
		{
			osem->addProjPSF(config.getValue<std::string>("proj_psf"));
		}

		// Sensitivity histogram and global scale factor
		std::unique_ptr<ProjectionData> sensitivityProjData = nullptr;
		if (!config.getValue<std::string>("sensitivity").empty())
		{
			std::cout << "Reading sensitivity histogram..." << std::endl;
			ASSERT_MSG(
			    !config.getValue<std::string>("sensitivity_format").empty(),
			    "No format specified for sensitivity histogram.");
			ASSERT_MSG(!io::isFormatListMode(
			               config.getValue<std::string>("sensitivity_format")),
			           "Sensitivity data has to be in a histogram format.");

			sensitivityProjData = io::openProjectionData(
			    config.getValue<std::string>("sensitivity"),
			    config.getValue<std::string>("sensitivity_format"), *scanner,
			    config.getAllArguments());

			const auto* sensitivityHis =
			    dynamic_cast<const Histogram*>(sensitivityProjData.get());
			ASSERT(sensitivityHis != nullptr);

			osem->setSensitivityHistogram(sensitivityHis);
			osem->setInvertSensitivity(
			    config.getValue<bool>("invert_sensitivity"));
		}
		osem->setGlobalScalingFactor(globalScale);

		// Sensitivity image(s)
		std::vector<std::unique_ptr<Image>> sensImages;
		bool needToMoveSensImage = true;
		if (sensImages_fname.empty())
		{
			ASSERT_MSG(osem->isImageParamsSet(),
			           "Image parameters file unspecified");

			addImagePSFtoReconIfNeeded(*osem,
			                           config.getValue<std::string>("psf"),
			                           config.getValue<std::string>("varpsf"));

			ioTimer.pause();
			sensTimer.run();

			std::cout << "Generating sensitivity image(s)..." << std::endl;
			osem->generateSensitivityImages(sensImages, outSens_fname);

			sensTimer.pause();
			ioTimer.run();
		}
		else if (osem->getExpectedSensImagesAmount() ==
		         static_cast<int>(sensImages_fname.size()))
		{
			std::cout << "Reading sensitivity image(s)..." << std::endl;
			for (auto& sensImg_fname : sensImages_fname)
			{
				sensImages.push_back(
				    std::make_unique<ImageOwned>(sensImg_fname));
			}
			needToMoveSensImage = config.getValue<bool>("move_sens");
		}
		else
		{
			std::cerr << "The number of sensitivity images given is "
			          << sensImages_fname.size() << std::endl;
			std::cerr << "The expected number of sensitivity images is "
			          << osem->getExpectedSensImagesAmount() << std::endl;
			throw std::invalid_argument(
			    "The number of sensitivity images given "
			    "doesn't match the number of "
			    "subsets specified. Note: For ListMode formats, exactly one "
			    "sensitivity image is required.");
		}

		const std::string lorMotion_fname =
		    config.getValue<std::string>("lor_motion");
		const std::string dynamicFraming_fname =
		    config.getValue<std::string>("dyn");

		// No need to read data input if in sens_only mode
		if (sensOnly && lorMotion_fname.empty())
		{
			printTimingStatistics(ioTimer, sensTimer, reconTimer);
			saveSummaryIfNeeded(*osem, saveSummary, outSens_fname);
			std::cout << "Done." << std::endl;
			return 0;
		}

		std::unique_ptr<ProjectionData> dataInput;
		if (!dataInputFilename.empty())
		{
			// Projection data Input file
			std::cout << "Reading input data..." << std::endl;
			dataInput =
			    io::openProjectionData(dataInputFilename, dataInputFormat,
			                           *scanner, config.getAllArguments());
			osem->setDataInput(dataInput.get());
		}

		std::shared_ptr<DynamicFraming> dynamicFraming;
		if (!dynamicFraming_fname.empty())
		{
			dynamicFraming =
			    std::make_shared<DynamicFraming>(dynamicFraming_fname);
		}

		std::shared_ptr<LORMotion> lorMotion;
		std::unique_ptr<ImageOwned> movedSensImage = nullptr;
		if (!lorMotion_fname.empty())
		{
			lorMotion = std::make_shared<LORMotion>(lorMotion_fname);

			if (needToMoveSensImage)
			{
				ASSERT(sensImages.size() == 1);
				const Image* unmovedSensImage = sensImages[0].get();
				ASSERT(unmovedSensImage != nullptr);

				ioTimer.pause();
				sensTimer.run();

				std::cout << "Moving sensitivity image..." << std::endl;

				if (dynamicFraming != nullptr)
				{
					// Case with dynamic framing

					if (useGPU)
					{
#if BUILD_CUDA
						auto movedSensImageDevice =
						    util::timeAverageMoveImageDynamicDevice(
						        *lorMotion, unmovedSensImage, *dynamicFraming,
						        {});
						movedSensImage = std::make_unique<ImageOwned>(
						    movedSensImageDevice->getParams());
						movedSensImage->allocate();
						movedSensImageDevice->transferToHostMemory(
						    movedSensImage.get());
#endif
					}
					else
					{
						movedSensImage = util::timeAverageMoveImageDynamic(
						    *lorMotion, unmovedSensImage, *dynamicFraming);
					}
				}
				else
				{
					// Case without dynamic framing

					if (dataInput == nullptr)
					{
						// Time average move based on all the frames
						if (useGPU)
						{
#if BUILD_CUDA
							auto movedSensImageDevice =
							    util::timeAverageMoveImageDevice(
							        *lorMotion, unmovedSensImage, {});
							movedSensImage = std::make_unique<ImageOwned>(
							    movedSensImageDevice->getParams());
							movedSensImage->allocate();
							movedSensImageDevice->transferToHostMemory(
							    movedSensImage.get());
#endif
						}
						else
						{
							movedSensImage = util::timeAverageMoveImage(
							    *lorMotion, unmovedSensImage);
						}
					}
					else
					{
						// Time average move based on the frames of the listmode
						const timestamp_t timeStart =
						    dataInput->getTimestamp(0);
						const timestamp_t timeStop =
						    dataInput->getTimestamp(dataInput->count() - 1);
						if (useGPU)
						{
#if BUILD_CUDA
							auto movedSensImageDevice =
							    util::timeAverageMoveImageDevice(
							        *lorMotion, unmovedSensImage, timeStart,
							        timeStop, {});
							movedSensImage = std::make_unique<ImageOwned>(
							    unmovedSensImage->getParams());
							movedSensImage->allocate();
							movedSensImageDevice->transferToHostMemory(
							    movedSensImage.get());
#endif
						}
						else
						{
							movedSensImage = util::timeAverageMoveImage(
							    *lorMotion, unmovedSensImage, timeStart,
							    timeStop);
						}
					}
				}

				sensTimer.pause();
				ioTimer.run();

				if (!config.getValue<std::string>("out_sens").empty())
				{
					// Overwrite sensitivity image
					std::cout << "Saving sensitivity image..." << std::endl;
					movedSensImage->writeToFile(
					    config.getValue<std::string>("out_sens"));
				}

				// Since this part is only for list-mode data, there is only one
				// sensitivity image
				osem->setSensitivityImage(movedSensImage.get());
			}
			else
			{
				std::cout << "Sensitivity image(s) already provided. No need "
				             "for time-averaging."
				          << std::endl;
				osem->setSensitivityImages(sensImages);
			}
		}
		else
		{
			std::cout
			    << "No motion file given. No need to move sensitivity image."
			    << std::endl;
			osem->setSensitivityImages(sensImages);
		}

		if (sensOnly)
		{
			printTimingStatistics(ioTimer, sensTimer, reconTimer);
			saveSummaryIfNeeded(*osem, saveSummary, outSens_fname);
			std::cout << "Done." << std::endl;
			return 0;
		}

		addImagePSFtoReconIfNeeded(*osem, config.getValue<std::string>("psf"),
		                           config.getValue<std::string>("varpsf"));

		// Input data as listmode (used by LOR motion and dynamic framing)
		auto* dataInput_lm = dynamic_cast<ListMode*>(dataInput.get());

		// Add Motion information in case it was provided
		if (lorMotion != nullptr)
		{
			if (useListMode)
			{
				// This error should normally never trigger
				ASSERT_MSG(dataInput_lm != nullptr,
				           "Input data has to be in ListMode format to include "
				           "motion correction");

				// Link input data to LOR motion (to allow event-by-event motion
				//  correction)
				dataInput_lm->addLORMotion(lorMotion);
			}
			else
			{
				std::cerr << "Warning: Event-by-event motion correction is not "
				             "available for Histogram data"
				          << std::endl;
			}
		}

		// Integrate dynamic framing in case it was provided
		if (dynamicFraming != nullptr)
		{
			if (useListMode)
			{
				// This error should normally never trigger
				ASSERT_MSG(dataInput_lm != nullptr,
				           "Input data has to be in ListMode format to include "
				           "dynamic framing");

				// Link input data to the dynamic framing
				dataInput_lm->addDynamicFraming(dynamicFraming);
			}
			else
			{
				std::cerr << "Warning: Dynamic framing is not available for "
				             "Histogram data"
				          << std::endl;
			}
		}

		if (config.getValue<float>("tof_width_ps") > 0.f)
		{
			ASSERT_MSG(
			    dataInput->hasTOF(),
			    "The input file does not have TOF data, yet, TOF configuration "
			    "was still provided to the reconstruction options");
			osem->addTOF(config.getValue<float>("tof_width_ps"),
			             config.getValue<int>("tof_n_std"),
			             config.getValue<float>("tof_bin_width_ps"));
		}
		else
		{
			ASSERT_MSG_WARNING(
			    !dataInput->hasTOF(),
			    "The input file has TOF data, but the TOF width "
			    "was not provided to the reconstruction options");
		}

		// Additive histograms
		std::unique_ptr<ProjectionData> randomsProjData = nullptr;
		if (!config.getValue<std::string>("randoms").empty())
		{
			std::cout << "Reading randoms histogram..." << std::endl;
			ASSERT_MSG(!config.getValue<std::string>("randoms_format").empty(),
			           "No format specified for randoms histogram");
			ASSERT_MSG(!io::isFormatListMode(
			               config.getValue<std::string>("randoms_format")),
			           "Randoms must be specified in histogram format");

			randomsProjData = io::openProjectionData(
			    config.getValue<std::string>("randoms"),
			    config.getValue<std::string>("randoms_format"), *scanner,
			    config.getAllArguments());
			const auto* randomsHis =
			    dynamic_cast<const Histogram*>(randomsProjData.get());
			ASSERT_MSG(randomsHis != nullptr,
			           "The randoms histogram provided does not inherit from "
			           "Histogram.");
			osem->setRandomsHistogram(randomsHis);
		}
		std::unique_ptr<ProjectionData> scatterProjData = nullptr;
		if (!config.getValue<std::string>("scatter").empty())
		{
			std::cout << "Reading scatter histogram..." << std::endl;
			ASSERT_MSG(!config.getValue<std::string>("scatter_format").empty(),
			           "No format specified for scatter histogram");
			ASSERT_MSG(!io::isFormatListMode(
			               config.getValue<std::string>("scatter_format")),
			           "Scatter must be specified in histogram format");

			scatterProjData = io::openProjectionData(
			    config.getValue<std::string>("scatter"),
			    config.getValue<std::string>("scatter_format"), *scanner,
			    config.getAllArguments());
			const auto* scatterHis =
			    dynamic_cast<const Histogram*>(scatterProjData.get());
			ASSERT_MSG(scatterHis != nullptr,
			           "The scatter histogram provided does not inherit from "
			           "Histogram.");
			osem->setScatterHistogram(scatterHis);
		}

		std::unique_ptr<ImageOwned> invivoAttImg = nullptr;
		if (!config.getValue<std::string>("att_invivo").empty())
		{
			ASSERT_MSG_WARNING(dataInput->hasMotion(),
			                   "An in-vivo attenuation image was provided but "
			                   "the data input has no motion");
			std::cout << "Reading in-vivo attenuation image..." << std::endl;
			invivoAttImg = std::make_unique<ImageOwned>(
			    config.getValue<std::string>("att_invivo"));
			osem->setInVivoAttenuationImage(invivoAttImg.get());
		}
		std::unique_ptr<ProjectionData> inVivoAcfProjData = nullptr;
		if (!config.getValue<std::string>("acf_invivo").empty())
		{
			std::cout << "Reading in-vivo ACF histogram..." << std::endl;
			ASSERT_MSG(
			    !config.getValue<std::string>("acf_invivo_format").empty(),
			    "No format specified for ACF histogram");
			ASSERT_MSG(!io::isFormatListMode(
			               config.getValue<std::string>("acf_invivo_format")),
			           "In-vivo ACF must be specified in histogram format");

			inVivoAcfProjData = io::openProjectionData(
			    config.getValue<std::string>("acf_invivo"),
			    config.getValue<std::string>("acf_invivo_format"), *scanner,
			    config.getAllArguments());
			const auto* inVivoAcfHis =
			    dynamic_cast<const Histogram*>(inVivoAcfProjData.get());
			ASSERT_MSG(
			    inVivoAcfHis != nullptr,
			    "The in-vivo ACF histogram provided does not inherit from "
			    "Histogram.");
			osem->setInVivoACFHistogram(inVivoAcfHis);
		}

		// Save steps
		const auto saveIterStep = config.getValue<int>("save_iter_step");
		const auto saveIterRanges =
		    config.getValue<std::string>("save_iter_ranges");
		ASSERT_MSG(saveIterStep >= 0, "save_iter_step must be positive.");
		util::RangeList ranges;
		if (saveIterStep > 0)
		{
			ranges = util::RangeList::makeRangeListStep(
			    0, osem->num_MLEM_iterations - 1, saveIterStep);
		}
		else if (!saveIterRanges.empty())
		{
			ranges.readFromString(saveIterRanges);
		}
		if (!ranges.empty())
		{
			osem->setSaveIterRanges(ranges, out_fname);
		}

		// Initial image estimate
		std::unique_ptr<ImageOwned> initialEstimate = nullptr;
		if (!config.getValue<std::string>("initial_estimate").empty())
		{
			initialEstimate = std::make_unique<ImageOwned>(
			    config.getValue<std::string>("initial_estimate"));
			osem->setInitialEstimate(initialEstimate.get());
		}

		ioTimer.pause();
		reconTimer.run();

		std::cout << "Launching reconstruction..." << std::endl;
		osem->reconstruct(out_fname);

		reconTimer.pause();

		printTimingStatistics(ioTimer, sensTimer, reconTimer);
		saveSummaryIfNeeded(*osem, saveSummary, out_fname);
		std::cout << "Done." << std::endl;
		return 0;
	}
	catch (const cxxopts::exceptions::exception& e)
	{
		std::cerr << "Error parsing options: " << e.what() << std::endl;
		return -1;
	}
	catch (const std::exception& e)
	{
		util::printExceptionMessage(e);
		return -1;
	}
}
