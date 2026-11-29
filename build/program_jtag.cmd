setMode -bs
setCable -port auto
identify
assignFile -p 1 -file "Nexys3Top.bit"
program -p 1
quit
