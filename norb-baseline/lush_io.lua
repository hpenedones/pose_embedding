-- (c) Hugo Penedones, 2010

local lush2torch =   { [507333715]={read='readDouble', constructor='Tensor'},
		       [507333716]={read='readInt', constructor='IntTensor'},	
		       [507333717]={read='readByte', constructor='ByteTensor'},
		       [507333718]={read='readShort', constructor='ShortTensor'}
			  }

function read_lush_tensor(filepath)
   local t
   local f = torch.DiskFile(filepath, 'r')
   f:binary()   
   print('reading ' .. filepath)
   t = read_lush_tensor_from_file(f)
   f:close()
   return t
end

function read_lush_tensor_from_file(f)   
   local tensor_type = f:readInt()
   local ndim = f:readInt()
   local sizes, inv_sizes = torch.LongStorage(ndim), torch.LongStorage(ndim)
   local total_size = 1
   
   for i=1,math.max(3,ndim) do
      local num = f:readInt()
      if (i <= ndim) then 
         sizes[i] = num
         inv_sizes[ndim-i+1] = sizes[i]
         total_size = total_size * sizes[i]
      end
   end 
   
   data = f[lush2torch[tensor_type].read](f,total_size)
   local tensor = torch[lush2torch[tensor_type].constructor](data, 1, inv_sizes)

   return tensor
end


