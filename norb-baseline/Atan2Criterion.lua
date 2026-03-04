local Atan2Criterion, parent = torch.class('nn.Atan2Criterion', 'nn.Module')

function Atan2Criterion:forward(input,y)
    local label = y[1]
    local a, b = input:select(2, label), y[2]

    self.z = math.atan2(a[2], a[1]) - math.atan2(b[2], b[1])
    self.output = math.abs(self.z)
    
    return self.output
end


function Atan2Criterion:backward(input, y) 
    local label = y[1]
    local a = input:select(2, label)
    local anorm = a:dot(a)

    self.gradInput:resizeAs(input)
    self.gradInput:zero()

    if self.z > 0 then
       self.gradInput[1][label] = - a[2] / anorm
       self.gradInput[2][label] =   a[1] / anorm
    else
       self.gradInput[1][label] =   a[2] / anorm
       self.gradInput[2][label] = - a[1] / anorm
    end

    return self.gradInput
end
