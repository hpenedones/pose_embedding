require('nn')
require('torch')



-- we hack Linear
local Linear = torch.getmetatable("nn.Linear")
local oldLinearUpdateParameters = Linear.updateParameters
function Linear:updateParameters(learningRate)
   oldLinearUpdateParameters(self, learningRate/self.weight:size(1))
end

-- we hack SpatialConvolution
local SpatialConvolution = torch.getmetatable("nn.SpatialConvolution")
local oldSpatialConvolutionUpdateParameters = SpatialConvolution.updateParameters
function SpatialConvolution:updateParameters(learningRate)
   oldSpatialConvolutionUpdateParameters(self, learningRate/(self.kW*self.kH*self.nInputPlane))
end
    -- we hack SpatialSubSampling                                                     
    local SpatialSubSampling = torch.getmetatable("nn.SpatialSubSampling")            
    local oldSpatialSubSamplingUpdateParameters = SpatialSubSampling.updateParameters 
    function SpatialSubSampling:updateParameters(learningRate)                        
       oldSpatialSubSamplingUpdateParameters(self, learningRate/(self.kW*self.kH))    
    end                                                                               
