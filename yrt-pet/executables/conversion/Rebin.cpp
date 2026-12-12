/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "../PluginOptionsHelper.hpp"
#include "yrt-pet/datastruct/IO.hpp"
#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include "yrt-pet/datastruct/projection/ListMode.hpp"
#include "yrt-pet/datastruct/projection/ProjectionList.hpp"
#include "yrt-pet/datastruct/projection/RandomsHistogram.hpp"
#include "yrt-pet/datastruct/projection/Rebinning.hpp"
#include "yrt-pet/datastruct/scanner/DetectorMask.hpp"
#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"
#include "yrt-pet/utils/Tools.hpp"

#include <cxxopts.hpp>
#include <iostream>

using namespace yrt;

int main(int argc, char** argv)
{
	try
	{
		io::ArgumentRegistry registry{};

		std::string coreGroup = "0. Core";
		std::string inputGroup = "1. Input";
		std::string sensitivityGroup = "2. Sensitivity";
		std::string rebinGroup = "3. Rebinning";
		std::string outputGroup = "4. Output";

		registry.registerArgument("scanner", "3D scanner parameters file", true,
		                          io::TypeOfArgument::STRING, "", coreGroup,
		                          "s");
		registry.registerArgument("num_threads", "Number of threads to use",
		                          false, io::TypeOfArgument::INT, -1,
		                          coreGroup);
		registry.registerArgument(
		    "rebin_type",
		    "Type of data to rebin. Possible values: data (prompts), additive "
		    "(randoms or scatter estimates, in counts), randoms (randoms "
		    "estimated from the singles rates of a list-mode input), "
		    "sensitivity (multiplicative factors, sensitivity times ACF)",
		    true, io::TypeOfArgument::STRING, "", coreGroup, "t");

		registry.registerArgument(
		    "input", "Input projection data file (data and additive types)",
		    false, io::TypeOfArgument::STRING, "", inputGroup, "i");
		registry.registerArgument(
		    "format",
		    "Input file format. Possible values: " + io::possibleFormats(),
		    false, io::TypeOfArgument::STRING, "", inputGroup, "f");
		registry.registerArgument(
		    "detmask", "Detector mask (to disable a given set of detectors)",
		    false, io::TypeOfArgument::STRING, "", inputGroup);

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
		registry.registerArgument(
		    "acf", "Attenuation correction factors histogram filename", false,
		    io::TypeOfArgument::STRING, "", sensitivityGroup);
		registry.registerArgument(
		    "acf_format",
		    "Attenuation correction factors histogram format. Possible "
		    "values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYHISTOGRAMS),
		    false, io::TypeOfArgument::STRING, "", sensitivityGroup);
		registry.registerArgument("att", "Attenuation image filename", false,
		                          io::TypeOfArgument::STRING, "",
		                          sensitivityGroup);
		registry.registerArgument(
		    "att_precorrect",
		    "Data type: divide each event (or bin) by its ACF, computed from "
		    "the attenuation image (att), before rebinning. The sensitivity "
		    "is then rebinned without attenuation",
		    false, io::TypeOfArgument::BOOL, false, sensitivityGroup);
		registry.registerArgument(
		    "precompute_acf",
		    "Compute the ACF of all the LORs at once by forward projection of "
		    "the attenuation image (faster, one float per LOR in memory). "
		    "Implied by gpu",
		    false, io::TypeOfArgument::BOOL, false, sensitivityGroup);
		registry.registerArgument(
		    "gpu", "Use the GPU to forward project the attenuation image",
		    false, io::TypeOfArgument::BOOL, false, sensitivityGroup);

		registry.registerArgument(
		    "max_ring_diff",
		    "Maximum ring difference kept in the rebinning (Default: maximum "
		    "ring difference of the scanner)",
		    false, io::TypeOfArgument::INT, -1, rebinGroup);
		registry.registerArgument(
		    "ring_planes",
		    "Put the planes on the rings and halfway between them instead of "
		    "spacing them evenly (not evenly spaced when there are gaps "
		    "between "
		    "blocks: use with the distance-driven projector)",
		    false, io::TypeOfArgument::BOOL, false, rebinGroup);

		registry.registerArgument(
		    "scale",
		    "Multiply the output by this factor (e.g. the scan duration in "
		    "seconds for randoms given in counts per second, such as the RH "
		    "format)",
		    false, io::TypeOfArgument::FLOAT, 1.0f, outputGroup);
		registry.registerArgument("out", "Output 2.5D histogram filename", true,
		                          io::TypeOfArgument::STRING, "", outputGroup,
		                          "o");
		registry.registerArgument(
		    "out_scanner",
		    "Write the 2.5D scanner (JSON and LUT) to this file. Use for the "
		    "first rebinning",
		    false, io::TypeOfArgument::STRING, "", outputGroup);
		registry.registerArgument(
		    "params",
		    "Image parameters file. With out_img_params, its transaxial grid "
		    "is kept and the axial grid is set to one slice per plane",
		    false, io::TypeOfArgument::STRING, "", outputGroup, "p");
		registry.registerArgument(
		    "out_img_params",
		    "Write image parameters with one slice per plane (requires "
		    "params and evenly spaced planes)",
		    false, io::TypeOfArgument::STRING, "", outputGroup);
		registry.registerArgument(
		    "rebin_scanner",
		    "Existing 2.5D scanner file (written by a previous rebinning with "
		    "out_scanner). Its parameters are checked against the current ones",
		    false, io::TypeOfArgument::STRING, "", outputGroup);

		plugin::addOptionsFromPlugins(registry,
		                              plugin::InputFormatsChoice::ALL);

		// Load configuration
		io::ArgumentReader config{
		    registry,
		    "Rebin 3D projection data into a 2.5D histogram (single-slice "
		    "rebinning, maximum ring difference of 0)"};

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

		const auto scanner_fname = config.getValue<std::string>("scanner");
		// Randoms estimation mode
		const auto rebinType_name = config.getValue<std::string>("rebin_type");
		const bool randomsFromSingles = rebinType_name == "randoms";
		const RebinType rebinType = randomsFromSingles ?
		                                RebinType::ADDITIVE :
		                                getRebinType(rebinType_name);
		const auto input_fname = config.getValue<std::string>("input");
		const auto input_format = config.getValue<std::string>("format");
		const auto detmask_fname = config.getValue<std::string>("detmask");
		const auto sens_fname = config.getValue<std::string>("sensitivity");
		const auto sens_format =
		    config.getValue<std::string>("sensitivity_format");
		const auto acf_fname = config.getValue<std::string>("acf");
		const auto acf_format = config.getValue<std::string>("acf_format");
		const auto att_fname = config.getValue<std::string>("att");
		const auto out_fname = config.getValue<std::string>("out");
		const auto outScanner_fname =
		    config.getValue<std::string>("out_scanner");
		const auto rebinScanner_fname =
		    config.getValue<std::string>("rebin_scanner");

		RebinParams params;
		params.maxRingDiff = config.getValue<int>("max_ring_diff");
		params.evenPlanes = !config.getValue<bool>("ring_planes");

		ASSERT_MSG(outScanner_fname.empty() != rebinScanner_fname.empty(),
		           "Provide either out_scanner (first rebinning) or "
		           "rebin_scanner (following rebinnings)");
		if (rebinType == RebinType::SENSITIVITY)
		{
			ASSERT_MSG(input_fname.empty(),
			           "The sensitivity type does not use an input file. Use "
			           "sensitivity, acf or att");
		}
		else
		{
			ASSERT_MSG(!input_fname.empty() && !input_format.empty(),
			           "The data, additive and randoms types require an "
			           "input file and its format");
		}
		const bool attPrecorrect = config.getValue<bool>("att_precorrect");
		ASSERT_MSG(!attPrecorrect ||
		               (rebinType == RebinType::DATA && !att_fname.empty()),
		           "att_precorrect requires the data type and an attenuation "
		           "image (att)");

		globals::setNumThreads(config.getValue<int>("num_threads"));
		std::cout << "Initializing scanner..." << std::endl;
		auto scanner = std::make_unique<Scanner>(scanner_fname);

		std::unique_ptr<DetectorMask> detmask = nullptr;
		if (!detmask_fname.empty())
		{
			std::cout << "Reading detector mask..." << std::endl;
			detmask = std::make_unique<DetectorMask>(detmask_fname);
			ASSERT(detmask->checkAgainstScanner(*scanner));
		}

		std::unique_ptr<Scanner> scanner2D = nullptr;
		std::unique_ptr<SSRB> ssrb = nullptr;
		if (!rebinScanner_fname.empty())
		{
			std::cout << "Reading 2.5D scanner..." << std::endl;
			scanner2D = std::make_unique<Scanner>(rebinScanner_fname);
			ssrb = std::make_unique<SSRB>(*scanner, *scanner2D, params);
			ssrb->checkRebinnedScannerFile(rebinScanner_fname);
		}
		else
		{
			ssrb = std::make_unique<SSRB>(*scanner, params);
			std::cout << "Writing 2.5D scanner..." << std::endl;
			ssrb->writeRebinnedScanner(outScanner_fname);
		}
		const auto outImgParams_fname =
		    config.getValue<std::string>("out_img_params");
		if (!outImgParams_fname.empty())
		{
			const auto params_fname = config.getValue<std::string>("params");
			ASSERT_MSG(!params_fname.empty(),
			           "out_img_params requires an image parameters file "
			           "(params) for the transaxial grid");
			const ImageParams transParams{params_fname};
			ssrb->getImageParams(transParams).writeToFile(outImgParams_fname);
			std::cout << "Image parameters written to " << outImgParams_fname
			          << std::endl;
		}

		std::cout << "Number of planes: " << ssrb->getNumPlanes()
		          << ", maximum ring difference used: "
		          << ssrb->getMaxRingDiff() << std::endl;

		auto histoOut =
		    std::make_unique<Histogram3DOwned>(ssrb->getScanner2D());
		histoOut->allocate();
		histoOut->clearProjections(0.0f);

		if (rebinType == RebinType::SENSITIVITY)
		{
			std::unique_ptr<ProjectionData> sensProjData = nullptr;
			const Histogram* sensHis = nullptr;
			if (!sens_fname.empty())
			{
				std::cout << "Reading sensitivity histogram..." << std::endl;
				ASSERT_MSG(!sens_format.empty(),
				           "No format specified for sensitivity histogram");
				sensProjData =
				    io::openProjectionData(sens_fname, sens_format, *scanner,
				                           config.getAllArguments());
				sensHis = dynamic_cast<const Histogram*>(sensProjData.get());
				ASSERT_MSG(sensHis != nullptr,
				           "Sensitivity data has to be in a histogram format");
			}

			std::unique_ptr<ProjectionData> acfProjData = nullptr;
			const Histogram* acfHis = nullptr;
			std::unique_ptr<ImageOwned> attImg = nullptr;
			if (!acf_fname.empty())
			{
				std::cout << "Reading ACF histogram..." << std::endl;
				ASSERT_MSG(!acf_format.empty(),
				           "No format specified for ACF histogram");
				acfProjData = io::openProjectionData(
				    acf_fname, acf_format, *scanner, config.getAllArguments());
				acfHis = dynamic_cast<const Histogram*>(acfProjData.get());
				ASSERT_MSG(acfHis != nullptr,
				           "ACF has to be in a histogram format");
			}
			else if (!att_fname.empty())
			{
				std::cout << "Reading attenuation image..." << std::endl;
				attImg = std::make_unique<ImageOwned>(att_fname);
			}

			std::cout << "Rebinning sensitivity..." << std::endl;
			const bool useGPU = config.getValue<bool>("gpu");
			const bool precomputeACF =
			    useGPU || config.getValue<bool>("precompute_acf");
			ssrb->rebinSensitivity(
			    *histoOut, sensHis, config.getValue<bool>("invert_sensitivity"),
			    acfHis, attImg.get(), detmask.get(), precomputeACF, useGPU);
		}
		else
		{
			std::cout << "Reading input data..." << std::endl;
			std::unique_ptr<ProjectionData> dataInput = io::openProjectionData(
			    input_fname, input_format, *scanner, config.getAllArguments());

			if (randomsFromSingles)
			{
				auto* listMode = dynamic_cast<ListMode*>(dataInput.get());
				ASSERT_MSG(listMode != nullptr,
				           "The randoms type requires a list-mode input");
				std::cout << "Estimating randoms from the singles rates..."
				          << std::endl;
				// Randoms rates in counts per second
				RandomsHistogram randomsHis{*scanner,
				                            listMode->getRandomsTimeWindow()};
				randomsHis.populateFromListMode(*listMode);
				float scanDuration_s =
				    static_cast<float>(listMode->getScanDuration()) / 1000.0f;
				std::cout << "Scan duration: " << scanDuration_s << " s"
				          << std::endl;
				std::cout << "Rebinning randoms..." << std::endl;
				ssrb->rebinAdditive(randomsHis, *histoOut, detmask.get());
				histoOut->getData() *= scanDuration_s;
			}
			else if (attPrecorrect)
			{
				// Value of each event (or bin) divided by its ACF
				std::cout << "Computing the ACF of the input data..."
				          << std::endl;
				ImageOwned attImg{att_fname};
				ProjectionListOwned dataPrecorrected{dataInput.get()};
				dataPrecorrected.allocate();
				dataPrecorrected.clearProjections(0.0f);
				util::forwProject(*scanner, attImg, dataPrecorrected,
				                  ProjectorType::SIDDON,
				                  config.getValue<bool>("gpu"));
				const ProjectionData* dataInput_ptr = dataInput.get();
				dataPrecorrected.operationOnEachBinParallel(
				    [&dataPrecorrected, dataInput_ptr](bin_t bin) -> float
				    {
					    const float acf = util::getAttenuationCoefficientFactor(
					        dataPrecorrected.getProjectionValue(bin));
					    return acf > 0.0f ?
					               dataInput_ptr->getProjectionValue(bin) /
					                   acf :
					               0.0f;
				    });
				std::cout << "Rebinning attenuation-corrected data..."
				          << std::endl;
				ssrb->rebinData(dataPrecorrected, *histoOut, detmask.get());
			}
			else if (rebinType == RebinType::DATA)
			{
				std::cout << "Rebinning data..." << std::endl;
				ssrb->rebinData(*dataInput, *histoOut, detmask.get());
			}
			else
			{
				std::cout << "Rebinning additive..." << std::endl;
				ssrb->rebinAdditive(*dataInput, *histoOut, detmask.get());
			}
		}

		const float scale = config.getValue<float>("scale");
		if (scale != 1.0f)
		{
			histoOut->getData() *= scale;
		}

		std::cout << "Writing 2.5D histogram..." << std::endl;
		histoOut->writeToFile(out_fname);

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
