local LookupLinear, parent = torch.class('nn.LookupLinear', 'nn.Module')



function LookupLinear:__init(nlayers,inputSize, outputSize)
   parent.__init(self)

   self.weightDecay = 0
  
   self.weight = torch.Tensor(inputSize, outputSize,nlayers)
   self.bias = torch.Tensor(outputSize, nlayers)
   self.gradWeight = torch.Tensor(inputSize, outputSize)
   self.gradBias = torch.Tensor(outputSize)
   

   -- state
   self.gradInput = {torch.Tensor(inputSize), torch.Tensor(1)}
   self.output:resize(outputSize)

   self.index=1
   self:reset()
end


function LookupLinear:reset(stdv)
   if stdv then
      stdv = stdv * math.sqrt(3)
   else
      stdv = 1./math.sqrt(self.weight:size(1))
   end

   for n=1,self.weight:size(3) do
       
 	for i=1,self.weight:select(3,n):size(2) do
      		self.weight:select(3,n):select(2, i):apply(function()
                                        return random.uniform(-stdv, stdv)
                                     end)
      		self.bias:select(2,n)[i] = random.uniform(-stdv, stdv)
   	end
   end
end

function LookupLinear:forward(inputs)
    	
    local M = inputs[1]
    self.index = inputs[2][1]

   self.output:copy(self.bias:select(2,self.index))
   self.output:addT2dotT1(1, self.weight:select(3,self.index):t(), M)

   return self.output
end

function LookupLinear:backward(inputs, gradOutput)

    local M = inputs[1]
    self.index = inputs[2][1]

   self.gradWeight:addT1outT1(1, M, gradOutput)
   self.gradBias:add(gradOutput)
  
   if self.weightDecay ~= 0 then
      self.gradWeight:add(self.weightDecay, self.weight:select(3,self.index))
   end
   
   self.gradInput[1]:zero()
   self.gradInput[1]:addT2dotT1(1, self.weight:select(3,self.index), gradOutput)
   self.gradInput[2][1] = 0 -- useless 	

   return self.gradInput
end

function LookupLinear:zeroGradParameters()
   self.gradWeight:zero()
   self.gradBias:zero()
end

function LookupLinear:updateParameters(learningRate)

   learningRate = learningRate/self.weight:size(1)  -- hacked

   self.weight:select(3,self.index):add(-learningRate, self.gradWeight)
   self.bias:select(2,self.index):add(-learningRate, self.gradBias)
end

function LookupLinear:write(file)
   parent.write(self, file)
   file:writeDouble(self.weightDecay)
   file:writeObject(self.weight)
   file:writeObject(self.bias)
   file:writeObject(self.gradWeight)
   file:writeObject(self.gradBias)
   file:writeInt(self.index)
end

function LookupLinear:read(file)
   parent.read(self, file)
   self.weightDecay = file:readDouble()
   self.weight = file:readObject()
   self.bias = file:readObject()
   self.gradWeight = file:readObject()
   self.gradBias = file:readObject()
   self.index = file:readInt()
end
