local L1Criterion, parent = torch.class('nn.L1Criterion', 'nn.Module')

function L1Criterion:__init(margin)
    parent.__init(self)
end 

function L1Criterion:forward(input,y)
    local label = y[1]
    local a, b = input:select(2, label), y[2]

    self.output = a:dist(b,1);
    return self.output
end

function L1Criterion:backward(input, y)

    local label = y[1]
    local a, b = input:select(2, label), y[2]   

    self.gradInput:resizeAs(input)
    self.gradInput:zero()

    for i=1,a:size(1) do
        if (a[i] - b[i]) > 0 then
            self.gradInput:select(2, label)[i] = 1
        else
            self.gradInput:select(2, label)[i] = -1
        end
    end
    return self.gradInput
end


