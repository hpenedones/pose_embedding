require 'torch'

local data = torch.DiskFile('temp.dataset'):binary():readObject()

local total_n, total_p = 0, 0
for _, d in ipairs(data) do 
	local n = 0
	for i = 1, #d do 
		local max = -math.huge
		for j = 1, #d do 
			local delta = d[j][2] - d[i][2] 
			max = math.max(max, math.min( (-delta) % (2*math.pi), delta % (2*math.pi) ) )
		end
		if max > math.pi / 2 then 
			n = n + 1
		end
	end
	print(n, #d)
	total_n, total_p = total_n + n, total_p + #d
end
print(total_n, total_p)
