subs=$1 
name=norb_cnn
out_dir=/idiap/user/hpenedo/experiments/$name/$subs
mkdir -p $out_dir

my_qsub='qsub -N '$name' -o '$out_dir' -e '$out_dir' '

common_args='-dir '$out_dir' -arch 10 -iter 100 -l1crit'

for nhu in 10 20 
do
    for lr in 0.01 0.05  
    do
        for l2 in '' '-l2'
        do
            for euf in '-noembedd' '-euf 0.1' '-euf 1'  
            do
                for valid in '' #  '-novalid' 
                do
                    # $my_qsub mysge.job 
                    echo $common_args -nhu1 $nhu -nhu2 $nhu -nhu3 $nhu -subs $subs -lr $lr $euf $l2 $valid
                done
            done
        done
    done
done












