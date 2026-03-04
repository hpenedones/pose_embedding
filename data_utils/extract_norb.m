
function [] = extract_norb ( filepath_prefix, output_folder)
 
% filepath_prefix = 'smallnorb-5x46789x9x18x6x2x96x96-training'
 side = 96	


 fid_images 	= fopen( strcat(filepath_prefix , '-dat.mat'),'r');
 fid_categories = fopen( strcat(filepath_prefix , '-cat.mat'),'r');
 fid_infos 		= fopen( strcat(filepath_prefix , '-info.mat'),'r');
 
 fid_index 		= fopen( strcat(output_folder , 'index.txt'),'w');
 
 % discard headers 
 fread(fid_images, 6*4,'uchar'); 
 fread(fid_categories, 5*4, 'uchar'); 
 fread(fid_infos, 5*4, 'uchar');
 
for i=1:24300
 
 img_0 = transpose(reshape(fread(fid_images,side*side),side,side));
 img_1 = transpose(reshape(fread(fid_images,side*side),side,side));
 
 category = fread(fid_categories,1,'int');
 instance = fread(fid_infos,1,'int');
 elevation= fread(fid_infos,1,'int') * 5 + 30; 
 azimuth  = fread(fid_infos,1,'int') * 10;
 lighting = fread(fid_infos,1,'int');
 
 
 filename_0 = sprintf( "img_0_%d_%d_%d_%d_%d.png", category, instance, elevation, azimuth, lighting);
 filename_1 = sprintf( "img_1_%d_%d_%d_%d_%d.png", category, instance, elevation, azimuth, lighting);


 fprintf(fid_index,"%s 0 %d %d %d %d %d\n", filename_0, category, instance, elevation, azimuth, lighting);
 fprintf(fid_index,"%s 1 %d %d %d %d %d\n", filename_1, category, instance, elevation, azimuth, lighting);
 
 fflush(fid_index);
 
 
 imwrite(img_0/255, strcat(output_folder,filename_0));
 imwrite(img_1/255, strcat(output_folder,filename_1));
 
 %subplot(1,2,1), imshow(img_0,[0 255]); % show the left image
 %subplot(1,2,2), imshow(img_1,[0 255]); % show the left image
 %k = waitforbuttonpress;

end
 	
