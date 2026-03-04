require('lab')
require('nn')

dofile('L2Norm.lua')
dofile('AngleCriterion.lua')

zob = 5
inputSize = {2,5}
outputSize = {2}
dh = 0.0000001

--mlp =  nn.Linear(5, 2)
mlp =  nn.Identity()
--criterion =  nn.MSECriterion()
criterion = nn.AngleCriterion(.1)

function checkGradient(name, input, gradInput, fx, x)
   local approxGradInput = torch.Tensor():resizeAs(gradInput)
   local totalInputSize = input:nElement()
   for k=1,totalInputSize do
      local saveInput_ = input:storage()[k+input:storageOffset()-1]
      input:storage()[k+input:storageOffset()-1] = input:storage()[k+input:storageOffset()-1] + dh
      fxdh = criterion:forward(mlp:forward(x), {zob, y})
      input:storage()[k+input:storageOffset()-1] = saveInput_
      approxGradInput:storage()[k] = (fxdh - fx)/dh
   end
   diff = (approxGradInput-gradInput):norm()
   print('[' .. name .. ']',  ' norm of difference = ' .. string.format('%12g', diff))
end

for i = 1,10 do
   x = lab.rand(unpack(inputSize))
   y = lab.rand(unpack(outputSize))

   fx = criterion:forward(mlp:forward(x), {zob, y})
   mlp:zeroGradParameters()
   gradInput = mlp:backward(x, criterion:backward(mlp.output, {zob, y}))

   checkGradient('gradInput', x, gradInput, fx, x)
--   checkGradient('gradWeight', mlp.weight, mlp.gradWeight, fx, x)
--   checkGradient('gradBias', mlp.bias, mlp.gradBias, fx, x)

--   print(approxGradInput)
--   print(gradInput)
   print('------------------------------------------------------------')
end

