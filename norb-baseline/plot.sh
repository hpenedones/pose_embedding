grep_expr=$1

folders=`(for dir in experiments*; do echo $dir; done  | sort -V -r | grep $grep_expr)`

for f in $folders 
do
	subs=`(echo $f | sed -r "s/.*subs=([0-9])/\1/")`
	if [[ $subs == *experiments* ]] 
	then
		subs=1
	fi
	test_err=`tail -n 1 $f/test-err`
	iterations=`wc -l $f/test-err`
	echo $subs $test_err $iterations
done


