#!/bin/bash
# Keep long training runs alive across WSL shutdowns.
#
# Started every 10 minutes by a Windows scheduled task, e.g.
#   schtasks /create /tn ludo_supervise /sc minute /mo 10 /f ^
#     /tr "wsl.exe -d Ubuntu -- bash /home/<user>/ludo-rl/scripts/supervise.sh"
# Each line of supervise.list is "<run name>|<module>|<arguments>". A run is
# (re)started unless it is already running or runs/<name>/DONE exists; the
# trainers resume from runs/<name>/resume.pt. The script then waits, which
# keeps the WSL session (and the runs) alive.
exec 9>/tmp/ludo_supervise.lock
flock -n 9 || exit 0
source ~/venvs/ludo/bin/activate
export PYTHONNOUSERSITE=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
[ -f supervise.list ] || exit 0
while IFS='|' read -r name module args; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  [ -f "runs/$name/DONE" ] && continue
  pgrep -f "name=$name( |$)" > /dev/null && continue
  echo "$(date '+%F %T') starting $name" >> logs/supervise.log
  # shellcheck disable=SC2086
  python -m "$module" $args name="$name" >> "logs/$name.log" 2>&1 &
done < supervise.list
wait
