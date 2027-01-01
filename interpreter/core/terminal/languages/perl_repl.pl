#!/usr/bin/env perl
# No strict 'vars': each block is a separate eval; bare $x = 1 should persist like
# perl -e one-liners. refs/subs stay strict for safety.
use strict qw(refs subs);
use warnings;
$| = 1;

# stop() resends SIGINT until the reader sees the completion marker. Once the
# eval has finished, a delayed signal must not hit Perl's default disposition
# and terminate the persistent session; the eval installs its own handler.
$SIG{INT} = 'IGNORE';

# Persistent Perl REPL for Open Interpreter execute blocks.
# Blocks end with __OI_END__ on its own line (injected by perl.py preprocess_code).

while (1) {
    my @lines;
    while (my $line = <STDIN>) {
        chomp $line;
        if ($line eq "__OI_END__") {
            last;
        }
        push @lines, $line . "\n";
    }
    last unless @lines;

    my $code = join "", @lines;
    {
        # stop() sends SIGINT to the root REPL; turn it into an eval error so
        # the interpreter loop survives and the block still reports completion.
        local $SIG{INT} = sub { die "Interrupted\n"; };
        eval $code;
    }
    if ($@) {
        chomp $@;
        print "##execution_error##\n$@\n";
    }
    print "##end_of_execution##\n";
}
