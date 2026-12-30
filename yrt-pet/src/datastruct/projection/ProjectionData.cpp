/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ProjectionData.hpp"
#include "yrt-pet/datastruct/projection/ProjectionProperties.hpp"
#include "yrt-pet/geometry/Constants.hpp"

#include "yrt-pet/geometry/Matrix.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/Types.hpp"

#include <limits>
#include <stdexcept>

namespace yrt
{

ProjectionData::ProjectionData(const Scanner& pr_scanner)
    : mr_scanner(pr_scanner)
{
}

void ProjectionData::operationOnEachBin(const std::function<float(bin_t)>& func)
{
	for (bin_t i = 0; i < count(); i++)
	{
		setProjectionValue(i, func(i));
	}
}

void ProjectionData::operationOnEachBinParallel(
    const std::function<float(bin_t)>& func)
{
	util::parallelForChunked(count(), globals::getNumThreads(),
	                         [func, this](size_t i, size_t /*tid*/)
	                         { setProjectionValue(i, func(i)); });
}

bool ProjectionData::isUniform() const
{
	return false;
}

bool ProjectionData::hasRandomsEstimates() const
{
	return false;
}

float ProjectionData::getRandomsTimeWindow() const
{
	return 0.f;
}

bool ProjectionData::hasMotion() const
{
	return false;
}

bool ProjectionData::hasDynamicFraming() const
{
	return getNumDynamicFrames() > 1;
}

size_t ProjectionData::getNumMotionFrames() const
{
	// By default, only one frame
	return 1ull;
}

size_t ProjectionData::getNumDynamicFrames() const
{
	// By default, only one frame
	return 1ull;
}

transform_t ProjectionData::getTransformOfMotionFrame(frame_t /*frame*/) const
{
	// Return identity rotation and null translation
	return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
}

float ProjectionData::getDurationOfMotionFrame(frame_t /*frame*/) const
{
	throw std::logic_error("getDurationOfMotionFrame unimplemented");
}

timestamp_t ProjectionData::getScanDuration() const
{
	throw std::logic_error("getScanDuration unimplemented");
}

float ProjectionData::getTOFValue(bin_t /*id*/) const
{
	throw std::logic_error("getTOFValue unimplemented");
}

float ProjectionData::getRandomsEstimate(bin_t /*id*/) const
{
	return 0.0f;
}

bool ProjectionData::hasTOF() const
{
	return false;
}

bool ProjectionData::hasArbitraryLORs() const
{
	return false;
}

Line3D ProjectionData::getArbitraryLOR(bin_t /*id*/) const
{
	throw std::logic_error("getArbitraryLOR Unimplemented");
}

std::set<ProjectionPropertyType>
    ProjectionData::getProjectionPropertyTypes() const
{
	std::set<ProjectionPropertyType> projPropertyTypes;
	if (hasTOF())
	{
		projPropertyTypes.insert(ProjectionPropertyType::TOF);
	}
	return projPropertyTypes;
}

void ProjectionData::collectProjectionProperties(
    const ProjectionPropertyManager& propManager, PropertyUnit* props,
    size_t pos, bin_t bin) const
{
	det_pair_t detPair{};
	const bool gatherDetPair = propManager.has(ProjectionPropertyType::DET_ID);
	if (gatherDetPair)
	{
		detPair = getDetectorPair(bin);
		propManager.setDataValue(props, pos, ProjectionPropertyType::DET_ID,
		                         detPair);
	}

	if (propManager.has(ProjectionPropertyType::LOR))
	{
		Line3D lor;
		if (gatherDetPair)
		{
			lor = getLOR(bin, &detPair);
		}
		else
		{
			lor = getLOR(bin);
		}
		propManager.setDataValue(props, pos, ProjectionPropertyType::LOR, lor);
	}

	if (propManager.has(ProjectionPropertyType::TOF))
	{
		float tofValue = 0.0f;
		if (hasTOF())
		{
			tofValue = getTOFValue(bin);
		}
		propManager.setDataValue(props, pos, ProjectionPropertyType::TOF,
		                         tofValue);
	}

	if (propManager.has(ProjectionPropertyType::TIMESTAMP))
	{
		propManager.setDataValue(props, pos, ProjectionPropertyType::TIMESTAMP,
		                         getTimestamp(bin));
	}

	if (propManager.has(ProjectionPropertyType::RANDOMS_ESTIMATE))
	{
		float randoms = 0.0f;
		if (hasRandomsEstimates())
		{
			randoms = getRandomsEstimate(bin);
		}
		propManager.setDataValue(
		    props, pos, ProjectionPropertyType::RANDOMS_ESTIMATE, randoms);
	}

	if (propManager.has(ProjectionPropertyType::DET_ORIENT))
	{
		auto [d1, d2] = getDetectorPair(bin);
		const Vector3D det1Orient = mr_scanner.getDetectorOrient(d1);
		const Vector3D det2Orient = mr_scanner.getDetectorOrient(d2);
		det_orient_t detOrient{det1Orient, det2Orient};
		propManager.setDataValue(props, pos, ProjectionPropertyType::DET_ORIENT,
		                         detOrient);
	}
	if (propManager.has(ProjectionPropertyType::DYNAMIC_FRAME))
	{
		frame_t dynamicFrame = 0;
		if (hasDynamicFraming())
		{
			dynamicFrame = getDynamicFrame(bin);
		}

		propManager.setDataValue(
		    props, pos, ProjectionPropertyType::DYNAMIC_FRAME, dynamicFrame);
	}
}

Line3D ProjectionData::getLOR(bin_t bin, const det_pair_t* detPair) const
{
	Line3D lor;

	if (hasArbitraryLORs())
	{
		lor = getArbitraryLOR(bin);
	}
	else
	{
		det_id_t d1, d2;
		if (detPair != nullptr)
		{
			d1 = detPair->d1;
			d2 = detPair->d2;
		}
		else
		{
			const det_pair_t currentDetPair = getDetectorPair(bin);
			d1 = currentDetPair.d1;
			d2 = currentDetPair.d2;
		}
		const Vector3D p1 = mr_scanner.getDetectorPos(d1);
		const Vector3D p2 = mr_scanner.getDetectorPos(d2);
		lor = Line3D{p1, p2};
	}

	if (hasMotion())
	{
		const frame_t frame = getMotionFrame(bin);
		const transform_t transfo = getTransformOfMotionFrame(frame);

		const Matrix MRot{transfo.r00, transfo.r01, transfo.r02,
		                  transfo.r10, transfo.r11, transfo.r12,
		                  transfo.r20, transfo.r21, transfo.r22};
		const Vector3D VTrans{transfo.tx, transfo.ty, transfo.tz};

		Vector3D point1Prim = MRot * lor.point1;
		point1Prim = point1Prim + VTrans;

		Vector3D point2Prim = MRot * lor.point2;
		point2Prim = point2Prim + VTrans;

		lor.update(point1Prim, point2Prim);
	}
	return lor;
}

timestamp_t ProjectionData::getTimestamp(bin_t /*id*/) const
{
	return 0u;
}

frame_t ProjectionData::getMotionFrame(bin_t /*id*/) const
{
	return 0u;
}

frame_t ProjectionData::getDynamicFrame(bin_t /*id*/) const
{
	return 0u;
}

const Scanner& ProjectionData::getScanner() const
{
	return mr_scanner;
}

// Note: If a bin is disabled, this should return {0, 0}
det_pair_t ProjectionData::getDetectorPair(bin_t id) const
{
	return {getDetector1(id), getDetector2(id)};
}

histo_bin_t ProjectionData::getHistogramBin(bin_t bin) const
{
	return getDetectorPair(bin);
}

void ProjectionData::clearProjections(float /*value*/)
{
	throw std::logic_error("clearProjections undefined on this object");
}

void ProjectionData::divideMeasurements(const ProjectionData* measurements,
                                        const BinIterator* binIter)
{
	const bin_t numBins = binIter->size();
	util::parallelForChunked(
	    numBins, globals::getNumThreads(),
	    [binIter, measurements, this](bin_t binIdx, size_t /*tid*/)

	    {
		    const bin_t bin = binIter->get(binIdx);
		    const float projValue = getProjectionValue(bin);
		    // to prevent numerical instability
		    if (projValue != 0.f)
		    {
			    setProjectionValue(bin, measurements->getProjectionValue(bin) /
			                                projValue);
		    }
	    });
}

}  // namespace yrt
