/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

/*
 * Bins list-mode events into per-frame, compact, parallel-beam sinograms of
 * dimensions [num_axial x num_angles x num_radial] (raw float32, C-order).
 * Designed for an NMF-based initialisation of the temporal basis H in
 * low-rank dynamic list-mode reconstructions.
 *
 * Sinogram coordinates of an LOR going from P1 to P2 (independent of the
 * order of P1 and P2):
 *  - phi in [0, pi[: angle of the transaxial normal of the LOR
 *  - s in ]-R, R[: signed distance from the scanner axis to the LOR along
 *    that normal (R: scanner radius). Uses the actual LOR end points, so it
 *    accounts for DOI and motion correction.
 *  - zMid: axial midpoint, (P1.z + P2.z) / 2
 * The sinograms are raw counts: no normalisation is applied, so the
 * detector-efficiency pattern is visible. It is constant over time, so it
 * only affects the spatial factor of an NMF, not H.
 *
 * Framing (one of the two, never both):
 *  - "--dyn": dynamic framing file, the same as for yrtpet_reconstruct (one
 *    timestamp in ms per line, n + 1 boundaries for n contiguous frames).
 *    Each event gets its frame from the list-mode format, exactly as in the
 *    reconstruction. Only [first, last[ boundary is loaded when the format
 *    has the "time_start" and "time_stop" options, as these use the same
 *    time reference as the dynamic framing of the format.
 *    "--time_start", "--time_stop" and "--time_step" are then not allowed.
 *  - Regular frames: "time_start" and "time_stop" are the input format's own
 *    options (formats LM, LM-DOI, NX, ...): the events are filtered at load
 *    time. There are (time_stop - time_start) / time_step frames. They start
 *    at time_start when the first loaded event is in [time_start, time_stop[
 *    (timestamps in the same time reference, e.g. LM), and at the first
 *    loaded event otherwise (e.g. absolute timestamps).
 *
 * Output:
 *  <out>_frame<NNN>.bin: one sinogram per frame
 *  <out>_manifest.txt:   one line per frame: "<filename> <start> <stop>"
 *  <out>_geometry.txt:   grid parameters, for importing in Python
 */

#include "../PluginOptionsHelper.hpp"
#include "yrt-pet/datastruct/IO.hpp"
#include "yrt-pet/datastruct/PluginFramework.hpp"
#include "yrt-pet/datastruct/projection/DynamicFraming.hpp"
#include "yrt-pet/datastruct/projection/ListMode.hpp"
#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/geometry/Constants.hpp"
#include "yrt-pet/geometry/Line3D.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Concurrency.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/ProgressDisplayMultiThread.hpp"
#include "yrt-pet/utils/Tools.hpp"
#include "yrt-pet/utils/Utilities.hpp"

#include <algorithm>
#include <cmath>
#include <cxxopts.hpp>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>

using namespace yrt;

// Every thread accumulates into its own copy of all the sinograms. The
//  binning is memory-bound, so a few threads are enough and this caps the
//  memory used by the per-thread buffers.
static constexpr int MaxNumThreads = 16;

// Returns the value of an integer option, or std::nullopt if it was not given
//  (or if it is not registered)
static std::optional<int> getOptionalInt(const io::OptionsResult& pr_args,
                                         const std::string& pr_name)
{
	const auto it = pr_args.find(pr_name);
	if (it == pr_args.end() ||
	    std::holds_alternative<std::monostate>(it->second))
	{
		return std::nullopt;
	}
	ASSERT_MSG(std::holds_alternative<int>(it->second),
	           "Option is expected to be an integer");
	return std::get<int>(it->second);
}

// Whether the given list-mode format uses the given option
static bool formatHasOption(const std::string& pr_format,
                            const std::string& pr_option)
{
	const plugin::OptionsList options =
	    plugin::PluginRegistry::instance().getAllOptions(
	        plugin::InputFormatsChoice::ONLYLISTMODES);
	const auto it = options.find(util::toUpper(pr_format));
	if (it == options.end())
	{
		return false;
	}
	return std::any_of(it->second.begin(), it->second.end(),
	                   [&pr_option](const plugin::OptionPerPlugin& option)
	                   { return option.first == pr_option; });
}

// Parallel-beam sinogram coordinates of an LOR. Returns false if the LOR has
//  no transaxial extent (no defined angle).
static bool computeSinogramCoordinates(const Line3D& pr_lor, float& pr_phi,
                                       float& pr_s, float& pr_zMid)
{
	// Order the end points so that the normal n = (-dy, dx) / |d| has an
	//  angle in [0, pi[. The computation is then the same, bit for bit,
	//  whatever the order of the end points in the list-mode.
	float dx = pr_lor.point2.x - pr_lor.point1.x;
	float dy = pr_lor.point2.y - pr_lor.point1.y;
	const bool swap = dx < 0.0f || (dx == 0.0f && dy > 0.0f);
	const Vector3D& p1 = swap ? pr_lor.point2 : pr_lor.point1;
	if (swap)
	{
		dx = -dx;
		dy = -dy;
	}

	const float length = std::sqrt(dx * dx + dy * dy);
	if (length <= 0.0f)
	{
		return false;
	}

	pr_phi = std::atan2(dx, -dy);
	pr_s = (p1.y * dx - p1.x * dy) / length;  // p1 . n
	pr_zMid = 0.5f * (pr_lor.point1.z + pr_lor.point2.z);
	return true;
}

int main(int argc, char** argv)
{
	try
	{
		io::ArgumentRegistry registry{};

		const std::string coreGroup = "0. Core";
		const std::string inputGroup = "1. Input";
		const std::string outputGroup = "2. Output";
		const std::string framingGroup = "3. Framing";
		const std::string sinoGroup = "4. Sinogram geometry";

		registry.registerArgument("scanner", "Scanner parameters file", true,
		                          io::TypeOfArgument::STRING, "", coreGroup,
		                          "s");
		registry.registerArgument(
		    "num_threads",
		    "Number of threads to use (at most " +
		        std::to_string(MaxNumThreads) + " are used)",
		    false, io::TypeOfArgument::INT, -1, coreGroup);

		registry.registerArgument("input", "Input list-mode file", true,
		                          io::TypeOfArgument::STRING, "", inputGroup,
		                          "i");
		registry.registerArgument(
		    "format",
		    "Input list-mode file format. Possible values: " +
		        io::possibleFormats(plugin::InputFormatsChoice::ONLYLISTMODES),
		    true, io::TypeOfArgument::STRING, "", inputGroup, "f");

		registry.registerArgument(
		    "out",
		    "Output prefix (files: <out>_frame<NNN>.bin, <out>_manifest.txt, "
		    "<out>_geometry.txt)",
		    true, io::TypeOfArgument::STRING, "", outputGroup, "o");

		// YD: "time_start" and "time_stop" are not registered here. They are
		//  options of the input formats (registered below), which filter the
		//  events at load time. They are read after parsing.
		registry.registerArgument(
		    "dyn",
		    "Dynamic framing file (as for yrtpet_reconstruct: one timestamp "
		    "in ms per line, n + 1 boundaries for n frames). Not allowed with "
		    "time_start, time_stop and time_step",
		    false, io::TypeOfArgument::STRING, "", framingGroup);
		// No default value, to know whether it was given
		registry.registerArgument(
		    "time_step",
		    "Frame duration in ms for regular frames covering "
		    "[time_start, time_stop[ (input format options). Required, with "
		    "time_stop, when dyn is not given",
		    false, io::TypeOfArgument::INT, framingGroup);

		registry.registerArgument("num_axial", "Number of axial bins", false,
		                          io::TypeOfArgument::INT, 20, sinoGroup);
		registry.registerArgument(
		    "num_angles", "Number of view-angle bins over [0, pi[", false,
		    io::TypeOfArgument::INT, 100, sinoGroup);
		registry.registerArgument(
		    "num_radial",
		    "Number of radial bins over ]-R, R[ (R: scanner radius)", false,
		    io::TypeOfArgument::INT, 100, sinoGroup);

		plugin::addOptionsFromPlugins(
		    registry, plugin::InputFormatsChoice::ONLYLISTMODES);

		// Load configuration
		io::ArgumentReader config{
		    registry,
		    "Bin list-mode data into per-frame compact sinograms "
		    "[num_axial x num_angles x num_radial], for an NMF-based "
		    "initialisation of the temporal basis H in low-rank dynamic "
		    "reconstructions."};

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
		const auto input_fname = config.getValue<std::string>("input");
		const auto input_format = config.getValue<std::string>("format");
		const auto out_prefix = config.getValue<std::string>("out");
		const int numThreadsArg = config.getValue<int>("num_threads");
		const auto dynamicFraming_fname = config.getValue<std::string>("dyn");
		const int numAxialArg = config.getValue<int>("num_axial");
		const int numAnglesArg = config.getValue<int>("num_angles");
		const int numRadialArg = config.getValue<int>("num_radial");

		const io::OptionsResult& allArgs = config.getAllArguments();
		const std::optional<int> timeStartArg =
		    getOptionalInt(allArgs, "time_start");
		const std::optional<int> timeStopArg =
		    getOptionalInt(allArgs, "time_stop");
		const std::optional<int> timeStepArg =
		    getOptionalInt(allArgs, "time_step");

		if (numAxialArg <= 0 || numAnglesArg <= 0 || numRadialArg <= 0)
		{
			throw std::invalid_argument(
			    "--num_axial, --num_angles and --num_radial must be positive");
		}

		const bool formatAppliesWindow =
		    formatHasOption(input_format, "time_start") &&
		    formatHasOption(input_format, "time_stop");

		// Framing: either a dynamic framing file or regular frames, never both
		const bool useDynFraming = !dynamicFraming_fname.empty();
		std::shared_ptr<DynamicFraming> dynamicFraming;
		timestamp_t timeStart;
		timestamp_t timeStop;
		timestamp_t timeStep = 0;  // Only for regular frames
		size_t numFrames;
		if (useDynFraming)
		{
			if (timeStartArg.has_value() || timeStopArg.has_value() ||
			    timeStepArg.has_value())
			{
				throw std::invalid_argument(
				    "--dyn cannot be combined with --time_start, --time_stop "
				    "or --time_step");
			}
			dynamicFraming =
			    std::make_shared<DynamicFraming>(dynamicFraming_fname);
			if (!dynamicFraming->isValid())
			{
				throw std::invalid_argument(
				    "The dynamic framing file " + dynamicFraming_fname +
				    " must contain at least two strictly increasing "
				    "timestamps");
			}
			numFrames = dynamicFraming->getNumFrames();
			timeStart = dynamicFraming->getStartingTimestamp(0);
			timeStop = dynamicFraming->getLastTimestamp();
			ASSERT_MSG_WARNING(formatAppliesWindow,
			                   "The input format does not use time_start and "
			                   "time_stop: all the events are loaded");
		}
		else
		{
			if (!timeStopArg.has_value() || !timeStepArg.has_value())
			{
				throw std::invalid_argument(
				    "--time_stop and --time_step are required when --dyn is "
				    "not given");
			}
			const int timeStartValue = timeStartArg.value_or(0);
			if (timeStartValue < 0)
			{
				throw std::invalid_argument(
				    "--time_start must be non-negative");
			}
			if (timeStopArg.value() <= timeStartValue)
			{
				throw std::invalid_argument(
				    "--time_stop must be greater than --time_start");
			}
			if (timeStepArg.value() <= 0)
			{
				throw std::invalid_argument("--time_step must be positive");
			}
			ASSERT_MSG_WARNING(formatAppliesWindow,
			                   "The input format does not use time_start and "
			                   "time_stop: all the events are loaded and the "
			                   "frames start at the first event of the file");

			timeStart = static_cast<timestamp_t>(timeStartValue);
			timeStop = static_cast<timestamp_t>(timeStopArg.value());
			timeStep = static_cast<timestamp_t>(timeStepArg.value());
			numFrames = static_cast<size_t>((timeStop - timeStart) / timeStep);
			if (numFrames == 0)
			{
				throw std::invalid_argument(
				    "--time_step is longer than the time window");
			}
		}

		const size_t numAxial = static_cast<size_t>(numAxialArg);
		const size_t numAngles = static_cast<size_t>(numAnglesArg);
		const size_t numRadial = static_cast<size_t>(numRadialArg);
		const size_t sinoSize = numAxial * numAngles * numRadial;
		const size_t totalSize = numFrames * sinoSize;

		globals::setNumThreads(numThreadsArg);
		const int numThreads =
		    std::min(globals::getNumThreads(), MaxNumThreads);

		std::cout << "Time window: [" << timeStart << ", " << timeStop
		          << "[ ms, " << numFrames << " frames ";
		if (useDynFraming)
		{
			std::cout << "from " << dynamicFraming_fname << std::endl;
		}
		else
		{
			std::cout << "of " << timeStep << " ms" << std::endl;
		}
		std::cout << "Sinogram shape: [" << numAxial << " axial x " << numAngles
		          << " angles x " << numRadial << " radial]" << std::endl;
		std::cout << "Memory needed: "
		          << static_cast<double>(totalSize * sizeof(float) *
		                                 (numThreads + 1)) /
		                 (1024.0 * 1024.0)
		          << " MB (" << numThreads << " threads)" << std::endl;

		// Load scanner
		std::cout << "Initializing scanner..." << std::endl;
		const auto scanner = std::make_unique<Scanner>(scanner_fname);
		const float axialFOV = scanner->axialFOV;
		const float radius = scanner->scannerRadius;

		const float axialStep = axialFOV / static_cast<float>(numAxial);
		const float angleStep = PI_FLT / static_cast<float>(numAngles);
		const float radialStep = 2.0f * radius / static_cast<float>(numRadial);

		// With a dynamic framing, only load [first, last[ boundary. The
		//  "time_start" and "time_stop" options of a format use the same time
		//  reference as its dynamic framing (e.g. relative to the first time
		//  tag for NX)
		io::OptionsResult loadArgs = allArgs;
		if (useDynFraming && formatAppliesWindow)
		{
			loadArgs["time_start"] = static_cast<int>(timeStart);
			loadArgs["time_stop"] = static_cast<int>(timeStop);
		}

		// Load input list-mode
		std::cout << "Reading input data..." << std::endl;
		const std::unique_ptr<ProjectionData> dataInput =
		    io::openProjectionData(input_fname, input_format, *scanner,
			                       loadArgs);
		auto* lm = dynamic_cast<ListMode*>(dataInput.get());
		ASSERT_MSG(lm != nullptr, "The input file seems to not be list-mode");

		const size_t numEvents = lm->count();
		if (numEvents == 0)
		{
			throw std::invalid_argument(
			    "No events loaded. Check the input file and the time window");
		}
		std::cout << "  " << numEvents << " events" << std::endl;

		timestamp_t t0 = timeStart;  // Only for regular frames
		if (useDynFraming)
		{
			// Frame of each event, given by the format (as in the
			//  reconstruction). Events outside the framing get -1.
			lm->addDynamicFraming(dynamicFraming);
		}
		else
		{
			// Frames start at time_start if the timestamps are in the same
			//  time reference as the window, and at the first loaded event
			//  otherwise (e.g. absolute timestamps). Events are assumed to be
			//  sorted in time.
			const timestamp_t firstTimestamp = lm->getTimestamp(0);
			const bool startAtTimeStart = formatAppliesWindow &&
			                              firstTimestamp >= timeStart &&
			                              firstTimestamp < timeStop;
			t0 = startAtTimeStart ? timeStart : firstTimestamp;
			std::cout << "Frames start at "
			          << (startAtTimeStart ? "time_start" : "the first event")
			          << " (timestamp " << t0 << " ms)" << std::endl;
		}

		std::cout << "Allocating per-thread sinograms..." << std::endl;
		std::vector<std::vector<float>> threadSinograms(
		    numThreads, std::vector<float>(totalSize, 0.0f));

		std::cout << "Binning events..." << std::endl;
		util::ProgressDisplayMultiThread progressBar(numThreads, numEvents, 5);
		util::parallelForChunked(
		    numEvents, numThreads,
		    [lm, useDynFraming, t0, timeStep, numFrames, sinoSize, numAxial,
			 numAngles, numRadial, axialFOV, radius, axialStep, angleStep,
			 radialStep, &threadSinograms, &progressBar](size_t evId, int tid)
		    {
			    progressBar.incrementProgress(tid);

			    size_t frame;
			    if (useDynFraming)
			    {
				    const frame_t dynFrame = lm->getDynamicFrame(evId);
				    if (dynFrame < 0)
				    {
					    return;
				    }
				    frame = static_cast<size_t>(dynFrame);
			    }
			    else
			    {
				    // Unsorted events before t0 wrap around and are skipped
				    //  too
				    const timestamp_t relTimestamp =
				        lm->getTimestamp(evId) - t0;
				    frame = static_cast<size_t>(relTimestamp / timeStep);
				    if (frame >= numFrames)
				    {
					    return;
				    }
			    }

			    float phi, s, zMid;
			    if (!computeSinogramCoordinates(lm->getLOR(evId), phi, s, zMid))
			    {
				    return;
			    }

			    const int axialBin = std::clamp(
			        static_cast<int>((zMid + 0.5f * axialFOV) / axialStep), 0,
			        static_cast<int>(numAxial) - 1);
			    const int angleBin =
			        std::clamp(static_cast<int>(phi / angleStep), 0,
					           static_cast<int>(numAngles) - 1);
			    const int radialBin =
			        std::clamp(static_cast<int>((s + radius) / radialStep), 0,
					           static_cast<int>(numRadial) - 1);

			    const size_t flatIdx =
			        frame * sinoSize +
			        static_cast<size_t>(axialBin) * numAngles * numRadial +
			        static_cast<size_t>(angleBin) * numRadial +
			        static_cast<size_t>(radialBin);
			    threadSinograms[tid][flatIdx] += 1.0f;
		    });

		// Serial reduction of the per-thread sinograms. Each per-thread buffer
		//  is freed once summed to limit the peak memory.
		std::cout << "Summing per-thread sinograms..." << std::endl;
		std::vector<float> sinograms(totalSize, 0.0f);
		for (int tid = 0; tid < numThreads; tid++)
		{
			for (size_t i = 0; i < totalSize; i++)
			{
				sinograms[i] += threadSinograms[tid][i];
			}
			std::vector<float>().swap(threadSinograms[tid]);
		}

		// Write geometry file
		const std::string geometry_fname = out_prefix + "_geometry.txt";
		std::ofstream geometryFile(geometry_fname);
		if (!geometryFile.is_open())
		{
			throw std::runtime_error("Cannot open file " + geometry_fname);
		}
		geometryFile << "num_frames " << numFrames << "\n"
		             << "num_axial " << numAxial << "\n"
		             << "num_angles " << numAngles << "\n"
		             << "num_radial " << numRadial << "\n"
		             << "framing " << (useDynFraming ? "file" : "regular")
		             << "\n"
		             << "time_start " << timeStart << "\n"
		             << "time_stop " << timeStop << "\n";
		if (!useDynFraming)
		{
			geometryFile << "time_step " << timeStep << "\n";
		}
		geometryFile << "coordinates parallel_beam\n"
		             << "axial_fov " << axialFOV << "\n"
		             << "angle_min 0\n"
		             << "angle_max " << PI_FLT << "\n"
		             << "radius " << radius << "\n"
		             << "radial_min " << -radius << "\n"
		             << "radial_max " << radius << "\n"
		             << "dtype float32\n"
		             << "order C\n"
		             << "# shape per frame: [num_axial, num_angles, num_radial]"
		             << std::endl;

		// Write frames and manifest
		std::cout << "Writing output files..." << std::endl;
		const std::string manifest_fname = out_prefix + "_manifest.txt";
		std::ofstream manifestFile(manifest_fname);
		if (!manifestFile.is_open())
		{
			throw std::runtime_error("Cannot open file " + manifest_fname);
		}

		const int numDigitsInFilename =
		    numFrames > 1 ?
		        util::numberOfDigits(static_cast<int>(numFrames) - 1) :
		        1;
		for (size_t frame = 0; frame < numFrames; frame++)
		{
			const std::string frame_fname =
			    out_prefix + "_frame" +
			    util::padZeros(static_cast<int>(frame), numDigitsInFilename) +
			    ".bin";
			std::ofstream frameFile(frame_fname, std::ios::binary);
			if (!frameFile.is_open())
			{
				throw std::runtime_error("Cannot open file " + frame_fname);
			}
			frameFile.write(
			    reinterpret_cast<const char*>(sinograms.data() +
				                              frame * sinoSize),
			    static_cast<std::streamsize>(sinoSize * sizeof(float)));

			timestamp_t frameStart;
			timestamp_t frameStop;
			if (useDynFraming)
			{
				frameStart = dynamicFraming->getStartingTimestamp(
				    static_cast<frame_t>(frame));
				frameStop = dynamicFraming->getStoppingTimestamp(
				    static_cast<frame_t>(frame));
			}
			else
			{
				frameStart = timeStart + frame * timeStep;
				frameStop = frameStart + timeStep;
			}
			manifestFile << frame_fname << " " << frameStart << " " << frameStop
			             << "\n";
		}
		manifestFile.flush();

		std::cout << "Manifest: " << manifest_fname << std::endl;
		std::cout << "Geometry: " << geometry_fname << std::endl;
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
