/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorProjector.hpp"

#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/datastruct/projection/BinIterator.hpp"
#include "yrt-pet/datastruct/projection/BinLoader.hpp"
#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include "yrt-pet/geometry/Constants.hpp"
#include "yrt-pet/operators/ProjectorDD.hpp"
#include "yrt-pet/operators/ProjectorSiddon.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Concurrency.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"
#include "yrt-pet/utils/Tools.hpp"

namespace yrt
{

OperatorProjector::OperatorProjector(
    const ProjectorParams& pr_projParams, const BinIterator* pp_binIter,
    const std::vector<Constraint*>& pr_constraints)
    : OperatorProjectorBase(pr_projParams, pp_binIter)
{
	// Create the specific projector
	mp_projector = Projector::create(pr_projParams);

	// initBinLoader will gather all the properties from the mp_projector
	//  object, which will give the specific Projector's list of needed
	//  properties
	initBinLoader(pr_constraints);
}

void OperatorProjector::initBinLoader(
    const std::vector<Constraint*>& pr_constraints)
{
	setupBinLoader(pr_constraints);
	allocateBuffers();
}

void OperatorProjector::applyA(const Variable* in, Variable* out)
{
	auto* dat = dynamic_cast<ProjectionData*>(out);
	auto* img = dynamic_cast<const Image*>(in);

	ASSERT_MSG(dat != nullptr, "Output variable has to be Projection data");
	ASSERT_MSG(img != nullptr, "Input variable has to be an Image");
	ASSERT_MSG(img->isMemoryValid(), "Image array is unallocated");
	ASSERT_MSG(binIter != nullptr, "BinIterator undefined");
	if (mp_projector->getUpdaterType() == UpdaterType::DEFAULT4D)
	{
		ASSERT_MSG(
		    util::doesDynamicFramingMatch(*dat, img->getParams()),
		    "The number of dynamic frames in the the projection data does "
		    "not match the image's fourth dimension");
	}

	mp_binLoader->parallelDoOnBins(
	    *dat, *binIter,
	    [&img, &dat, this](const ProjectionPropertyManager& propManager,
	                       PropertyUnit* propStruct, size_t pos, bin_t bin)
	    {
		    const float imProj = mp_projector->forwardProjection(
		        img, propManager, propStruct, pos);
		    dat->setProjectionValue(bin, imProj);
	    });
}

void OperatorProjector::applyAH(const Variable* in, Variable* out)
{
	auto* dat = dynamic_cast<const ProjectionData*>(in);
	auto* img = dynamic_cast<Image*>(out);

	ASSERT_MSG(dat != nullptr, "Input variable has to be Projection data");
	ASSERT_MSG(img != nullptr, "Output variable has to be an Image");
	ASSERT_MSG(img->isMemoryValid(), "Image array is unallocated");
	ASSERT_MSG(binIter != nullptr, "BinIterator undefined");
	if (mp_projector->getUpdaterType() == UpdaterType::DEFAULT4D)
	{
		ASSERT_MSG(
		    util::doesDynamicFramingMatch(*dat, img->getParams()),
		    "The number of dynamic frames in the the projection data does "
		    "not match the image's fourth dimension");
	}

	mp_binLoader->parallelDoOnBins(
	    *dat, *binIter,
	    [&img, &dat, this](const ProjectionPropertyManager& propManager,
	                       PropertyUnit* propStruct, size_t pos, bin_t bin)
	    {
		    const float projValue = dat->getProjectionValue(bin);
		    if (std::abs(projValue) == 0.0f)
		    {
			    return;
		    }
		    mp_projector->backProjection(img, propManager, propStruct, pos,
		                                 projValue);
	    });
}

void OperatorProjector::addTOF(float tofWidth_ps, int tofNumStd)
{
	mp_projector->addTOF(tofWidth_ps, tofNumStd);
}

void OperatorProjector::addProjPSF(const std::string& projPsf_fname)
{
	mp_projector->addProjPSF(projPsf_fname);
}

const TimeOfFlightHelper* OperatorProjector::getTOFHelper() const
{
	return mp_projector->getTOFHelper();
}

const ProjectionPsfManager* OperatorProjector::getProjectionPsfManager() const
{
	return mp_projector->getProjectionPsfManager();
}

void OperatorProjector::setUpdater(std::unique_ptr<ProjectorUpdater> pp_updater)
{
	mp_projector->setUpdater(std::move(pp_updater));
}

std::set<ProjectionPropertyType>
    OperatorProjector::getProjectionPropertyTypes() const
{
	auto projProperties = mp_projector->getProjectionPropertyTypes();

	// It is impossible to know yet, and from the OperatorProjector alone, if
	//  dynamic frame will vary or not. It depends on whether the image
	//  parameters that will be used has nt > 1 and whether the data input has
	//  a dynamic framing or not. Therefore, we always gather it in case it
	//  is needed.
	projProperties.insert(ProjectionPropertyType::DYNAMIC_FRAME);

	return projProperties;
}

void OperatorProjector::allocateBuffers()
{
	const int numThreads = globals::getNumThreads();

	// We allocate one row of properties for every thread
	mp_binLoader->allocate(numThreads);
}

ProjectorUpdater* OperatorProjector::getUpdater()
{
	return mp_projector->getUpdater();
}

const BinLoader* OperatorProjector::getBinLoader() const
{
	return mp_binLoader.get();
}

PropertyUnit* OperatorProjector::getProjectionProperties() const
{
	return mp_binLoader->getProjectionPropertiesRawPointer();
}

PropertyUnit* OperatorProjector::getConstraintVariables() const
{
	return mp_binLoader->getConstraintVariablesRawPointer();
}

void OperatorProjector::setupBinLoader(
    const std::vector<Constraint*>& pr_constraints)
{
	// Determine projection property types from projector
	auto projProperties = getProjectionPropertyTypes();

	mp_binLoader = std::make_unique<BinLoader>(pr_constraints, projProperties);
}

unsigned int OperatorProjector::getElementSize() const
{
	const BinLoader* binFilter = getBinLoader();
	ASSERT(binFilter != nullptr);
	return binFilter->getPropertyManager().getElementSize();
}

}  // namespace yrt
