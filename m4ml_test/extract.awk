BEGIN {
    # Print metadata lines
    print "# Type: m4ml"
    print "# Amount of Clients: 5"
    print "# Mu: 1.0"
    print "# % Staggerers: 100"
    print "Dataset: CIFAR"

    # Print the CSV header
    print "rounds,training loss,training accuracy,time"
    
    # Set the field separator to handle the log prefix split
    FS = "fit progress: "
}

# Target only lines containing "fit progress:"
/fit progress:/ {
    # $2 contains everything after "fit progress: " -> (98, 0.04530624641431496, {'accuracy': 0.8634}, 1693.8926315889694)
    data = $2
    
    # Remove the outer parentheses and the dictionary formatting
    gsub(/[()]/, "", data)              # Removes '(' and ')'
    gsub(/\{'accuracy': /, "", data)    # Removes "{'accuracy': "
    gsub(/\}/, "", data)                # Removes "}"
    gsub(/ /, "", data)                 # Removes any stray spaces
    
    # Print the cleaned, comma-separated line
    print data
}
