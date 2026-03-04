require 'nn'

local LookupSpatialConvolution, parent = torch.class('nn.LookupSpatialConvolution', 'nn.Module')

function LookupSpatialConvolution:__init(nLookup, nInputPlane, nOutputPlane, kW, kH, dW, dH)
   parent.__init(self)

   self.spatialconv = nn.SpatialConvolution( nInputPlane, nOutputPlane, kW, kH, dW, dH)

   local s = torch.LongStorage(5)
   s[1]=nLookup; s[2] = kW; s[3] = kH; s[4] = nInputPlane; s[5]=nOutputPlane 
   self.weight = torch.Tensor(s)
   self.bias = torch.Tensor(nLookup, nOutputPlane)
   self.output = self.spatialconv.output
   self.gradInput = {self.spatialconv.gradInput, torch.Tensor(1):fill(0)}
   self:reset()
end

function LookupSpatialConvolution:reset(stdv)
   if stdv then
      stdv = stdv * math.sqrt(3)
   else
      stdv = 1/math.sqrt( self.spatialconv.kW * self.spatialconv.kH * self.spatialconv.nInputPlane)
   end
   self.weight:apply(function() return random.uniform(-stdv, stdv) end)
   self.bias:apply(  function() return random.uniform(-stdv, stdv) end)   
end

function LookupSpatialConvolution:forward(inputs)
    	
    local in_tensor = inputs[1]
    local index = inputs[2][1]

 -- change only pointers instead of copying
  self.spatialconv.weight = self.weight[index]
  self.spatialconv.bias = self.bias[index]

  self.spatialconv:forward(in_tensor)	

   return self.output
end

function LookupSpatialConvolution:backward(inputs, gradOutput)

    local in_tensor = inputs[1]
    local index = inputs[2][1]

   -- assumes a forward with the same inputs was call before
   self.spatialconv:backward(in_tensor, gradOutput)

   return self.gradInput
end

function LookupSpatialConvolution:zeroGradParameters()
   self.spatialconv:zeroGradParameters()
end

function LookupSpatialConvolution:updateParameters(learningRate)
   self.spatialconv:updateParameters(learningRate)
end

function LookupSpatialConvolution:write(file)
   parent.write(self, file)
   file:writeObject(self.spatialconv)
   file:writeObject(self.weight)
   file:writeObject(self.bias)
end

function LookupSpatialConvolution:read(file)
   parent.read(self, file)
   self.spatialconv = file:readObject()	
   self.weight = file:readObject()
   self.bias = file:readObject()
end
