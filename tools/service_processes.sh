# Shared by the Linux build and launch guards. Match executable identity, not
# arbitrary paths in a terminal or editor's arguments.
running_service_processes() {
  local proc exe name arg found=1 index
  local -a argv
  for proc in /proc/[0-9]*; do
    exe=$(readlink -- "$proc/exe" 2>/dev/null) || continue
    name=${exe##*/}
    name=${name% (deleted)}
    case "$name" in
      qwenox*|gdec*|flash_serve) ;;
      python*|pypy*)
        mapfile -d '' -t argv 2>/dev/null <"$proc/cmdline" || continue
        # Only the script operand identifies the legacy Python server.
        for ((index=1; index<${#argv[@]}; index++)); do
          arg=${argv[index]}
          case "$arg" in
            --) index=$((index+1)); break ;;
            -c*|-m*|-) continue 2 ;;
            -W|-X|--check-hash-based-pycs) index=$((index+1)) ;;
            -*) ;;
            *) break ;;
          esac
        done
        arg=${argv[index]-}
        [[ ${arg##*/} == serve_api.py ]] || continue
        name="$name serve_api.py"
        ;;
      *) continue ;;
    esac
    printf '%s %s\n' "${proc##*/}" "$name"
    found=0
  done
  return "$found"
}
