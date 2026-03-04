
local img_base_path = "/home/mlshack/hpenedones/data/amsterdam/png4/"
local img_options_str = " width=96 height=96 style=\"border-style: none\""

function get_image_path(obj_id, view_id)
  

  local image_path =  img_base_path .. obj_id .. "/" .. obj_id  .. "_r" .. view_id .. ".png"

  return image_path

end


function get_histogram_path(obj_id)

    return output_folder .. obj_id .. ".png" 

end

function img_tags(img_path)

  return  "<a href=\"" .. img_path .. "\"><img " .. img_options_str  .. "src=\"" .. img_path ..  "\"></a>"

end


function get_row_of_images(obj_id, view_ids)

    local html_code = {}
    
    for _,view in ipairs(view_ids) do

      table.insert(html_code, "<td>" .. img_tags( get_image_path(obj_id, view) ) .. "</td>") 

    end
    
    return table.concat(html_code)

end


function table_from_stdin()

  local rank_table = {}

  for line in io.lines() do

    local next_token_func = string.gmatch(line, "[^%s]+")

    local err = next_token_func()
    local object_str = next_token_func()
    local object_id = tonumber( string.gsub(object_str, "object_", "") , 10)
    
    table.insert(rank_table, { test_error = err, object_id = object_id })
  end

  table.sort(rank_table, function (a,b) return a.test_error < b.test_error end )

  return rank_table

end

function preprocess_table(rank_table)


   for i=1,#rank_table do

    rank_table[i].object_id = tonumber( string.gsub(rank_table[i].object_id, "object_", "") , 10)
    
  end

  table.sort(rank_table, function (a,b) return a.test_error < b.test_error end )

end


function gen_html_index(rank_table, output_folder)
 
  preprocess_table(rank_table)
  local index_file = assert(io.open(output_folder .. "/index.htm", "w"))
  index_file:write ([[<html>
                      <head>
                      <style>
                      body {font-size:50%;}
                      p {font-size:50%}
                      </style>
                      </head>
                     <body>
                     <table>]])
  
  for _,cell in ipairs(rank_table) do

    index_file:write ("<tr>")
    index_file:write ( get_row_of_images(cell.object_id, {0,60,120,180,240, 300}) )
    index_file:write ("<td>", img_tags(output_folder .. "hist_object_" .. cell.object_id .. ".png" ), "</td>")
    index_file:write ("<td>", cell.test_error, "</td>")
    index_file:write ("</tr>")
  
  end

  index_file:write ("</table></body></html>")
  index_file:close()

end

