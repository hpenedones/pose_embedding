

function print_global_variables()

	local my_ordered_table = {}

	for var_name, value in pairs(_G) do 
		if (type(_G[var_name]) ~= "function") then 
			table.insert(my_ordered_table, type(_G[var_name]) .. "\t" .. var_name .. (" "):rep(35-#var_name) .. tostring(value)) 
		end 
	end

	table.sort(my_ordered_table)
	
	print "------------------ GLOBAL VARIABLES -----------------------"
	for _, line in pairs(my_ordered_table) do
		print("GLB_VAR ", line)
	end
	print "-----------------------------------------------------------"
end


function right_circ_shift(matrix)

        local nb_rows, nb_cols = matrix:size()[1], matrix:size()[2]

        local temp = torch.Tensor(nb_rows):copy(matrix:select(2, nb_cols))
        
        for i=nb_cols,2,-1 do

               matrix:select(2,i):copy(matrix:select(2,i-1))
        end
        
        matrix:select(2,1):copy(temp)

        return matrix
end


function rnd(lim)
	return random.random()%(2*lim+1) - lim
end

-- splits a string into tokens
function split(str, pat)
   local t = {}  -- NOTE: use {n = 0} in Lua-5.0
   local fpat = "(.-)" .. pat
   local last_end = 1
   local s, e, cap = str:find(fpat, 1)
   while s do
      if s ~= 1 or cap ~= "" then
         table.insert(t,cap)
      end
      last_end = e+1
      s, e, cap = str:find(fpat, last_end)
   end
   if last_end <= #str then
      cap = str:sub(last_end)
      table.insert(t, cap)
   end
   return t
end


function load_from_disk(filepath)

        print ("Loading from " .. filepath )
        local file = torch.DiskFile(filepath, 'r'):binary()
        object=file:readObject()
        file:close()
        
        return object
end

function save_to_disk(object, filepath)

        print ("Saving to " .. filepath )
        local file = torch.DiskFile(filepath, 'w'):binary()
        file:writeObject(object)
        file:close()

end

