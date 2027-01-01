#!/usr/bin/env perl
# No strict 'vars': each block is a separate eval; bare $x = 1 should persist like
# perl -e one-liners. refs/subs stay strict for safety.
use strict qw(refs subs);
use warnings;
$| = 1;

# stop() resends the stop signal until the reader sees the completion marker.
# Once the eval has finished, a delayed signal must not hit Perl's default
# disposition and terminate the persistent session; the eval installs its own
# handler. Native Windows root interrupts arrive as SIGBREAK, POSIX ones as
# SIGINT. Git Bash ships an MSYS/Cygwin Perl; the driver interrupts it through
# Cygwin's process table because Windows console control events do not reach a
# pipe-only runtime's Perl signal handlers.
my @stop_signals;
if ($^O eq 'MSWin32') {
    @stop_signals = ('INT', 'BREAK');
} elsif ($^O eq 'msys' || $^O eq 'cygwin') {
    @stop_signals = ('INT', 'QUIT');
} else {
    @stop_signals = ('INT');
}
$SIG{$_} = 'IGNORE' for @stop_signals;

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
        # stop() sends the root REPL its platform stop signal; turn it into an
        # eval error so the interpreter loop survives and the block still
        # reports completion.
        local @SIG{@stop_signals} =
            (sub { die "Interrupted\n"; }) x @stop_signals;
        eval $code;
    }
    if ($@) {
        chomp $@;
        print "##execution_error##\n$@\n";
    }
    print "##end_of_execution##\n";
}
