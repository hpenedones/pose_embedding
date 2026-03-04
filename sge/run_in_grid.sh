#!/bin/bash
#=== SETSHELL emulation ============================
export SETSHELLPATH=/com/softs/setshell/out-Debian
SETSHELL="/com/softs/setshell/bin/dosetshell -s sh"
. $($SETSHELL sge)
#===================================================


data_prefix=/idiap/user/hpenedo/datasets/norb-small/torch-dataset-
base_folder=/idiap/user/hpenedo/experiments/norb-embedd-cross-val/


function run_job {

out_folder=$base_folder/$1/
mkdir $out_folder
qsub  -o ${out_folder} -e ${out_folder} sge_wrapper.job ${data_prefix} ${out_folder} ${@:2:$#} 

}


# LIST OF EXPERIMENTS TO RUN
# first argument is the folder name where to put the results
# remaining arguments are the options to pass to the program (mandatory arguments are already fixed in this script)

for inst in 5 7 8 9 10 
do 

run_job linear_no_embedd_$inst 	-learner 1 -log_output -leave_out $inst -normalize 
run_job linear_embed_$inst	-learner 1 -log_output -leave_out $inst -normalize -do_embedd

run_job mlp_no_embedd_$inst	-learner 2 -log_output -leave_out $inst -normalize
run_job mlp_embedd_$inst	-learner 2 -log_output -leave_out $inst -normalize -do_embedd 

run_job cnn_no_embedd_$inst 	-learner 3 -log_output -leave_out $inst -normalize 
run_job cnn_embedd_$inst	-learner 3 -log_output -leave_out $inst -normalize -do_embedd 

run_job big_cnn_no_embedd_$inst	-learner 3 -M 50 -log_output -leave_out $inst -normalize 
run_job big_cnn_embedd_$inst 	-learner 3 -M 50 -log_output -leave_out $inst -normalize -do_embedd 

done


