require 'lab'
local L2Norm, parent = torch.class('nn.L2Norm', 'nn.Module')

function L2Norm:forward(input)
   local dim = input:size(2)
   self.output:resize(dim)
   for i=1,dim do
      self.output[i] = lab.norm(input:select(2, i), 2)
   end
   return self.output
end

function L2Norm:backward(input, gradOutput)
  self.gradInput:resizeAs(input)
  self.gradInput:copy(input)

  for i=1,input:size(1) do
     self.gradInput:select(1, i):cdiv(self.output)
     self.gradInput:select(1, i):cmul(gradOutput)
  end

 return self.gradInput
end
