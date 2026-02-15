#!/bin/bash
# Helper script to download and prepare datasets for training
# This script provides examples for downloading Pile, Tulu-v2, and OpenHermes datasets

set -e  # Exit on error

# Configuration
TOKENIZER_PATH="../qwen3_06b_base"
DATA_DIR="./data"
MAX_LENGTH=2048
NUM_PROC=$(($(nproc) - 1))

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

# Function to download a dataset
download_dataset() {
    local dataset_name=$1
    local output_path=$2
    local num_shards=$3
    local apply_chat=$4
    
    print_info "Downloading ${dataset_name}..."
    
    local cmd="python3 download_and_tokenize.py \
        --dataset_name ${dataset_name} \
        --output ${output_path} \
        --tokenizer ${TOKENIZER_PATH} \
        --max_length ${MAX_LENGTH} \
        --num_shards ${num_shards} \
        --num_proc ${NUM_PROC} \
        --split_ratio 0.8"
    
    if [ "$apply_chat" = "true" ]; then
        cmd="${cmd} --apply_chat_template"
    fi
    
    eval $cmd
    
    if [ $? -eq 0 ]; then
        print_success "${dataset_name} downloaded successfully to ${output_path}"
    else
        print_warning "Failed to download ${dataset_name}"
        return 1
    fi
}

# Parse command line arguments
DOWNLOAD_PILE=false
DOWNLOAD_TULU=false
DOWNLOAD_OPENHERMES=false
DOWNLOAD_TULU_V3=false
DOWNLOAD_SLIMPJAMA=false
DOWNLOAD_FINEWEB=false
DOWNLOAD_ALL=false

PILE_SHARDS=500
TULU_SHARDS=500
OPENHERMES_SHARDS=500
TULU_V3_SHARDS=500
SLIMPJAMA_SHARDS=1000
FINEWEB_SHARDS=500

while [[ $# -gt 0 ]]; do
    case $1 in
        --all)
            DOWNLOAD_ALL=true
            shift
            ;;
        --pile)
            DOWNLOAD_PILE=true
            shift
            ;;
        --tulu)
            DOWNLOAD_TULU=true
            shift
            ;;
        --tulu-v3)
            DOWNLOAD_TULU_V3=true
            shift
            ;;
        --openhermes)
            DOWNLOAD_OPENHERMES=true
            shift
            ;;
        --slimpajama)
            DOWNLOAD_SLIMPJAMA=true
            shift
            ;;
        --fineweb)
            DOWNLOAD_FINEWEB=true
            shift
            ;;
        --fineweb-shards)
            FINEWEB_SHARDS="$2"
            shift 2
            ;;
        --slimpajama-shards)
            SLIMPJAMA_SHARDS="$2"
            shift 2
            ;;
        --pile-shards)
            PILE_SHARDS="$2"
            shift 2
            ;;
        --tulu-shards)
            TULU_SHARDS="$2"
            shift 2
            ;;
        --tulu-v3-shards)
            TULU_V3_SHARDS="$2"
            shift 2
            ;;
        --openhermes-shards)
            OPENHERMES_SHARDS="$2"
            shift 2
            ;;
        --slimpajama-shards)
            SLIMPJAMA_SHARDS="$2"
            shift 2
            ;;
        --tokenizer)
            TOKENIZER_PATH="$2"
            shift 2
            ;;
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --max-length)
            MAX_LENGTH="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --all                Download all datasets"
            echo "  --pile               Download Pile dataset"
            echo "  --tulu               Download Tulu-v2 dataset"
            echo "  --tulu-v3            Download Tulu-v3.1-8b dataset"
            echo "  --openhermes         Download OpenHermes-2.5 dataset"
            echo "  --slimpajama         Download SlimPajama-6B dataset"
            echo "  --fineweb            Download FineWeb EDU dataset"
            echo "  --pile-shards N      Number of shards for Pile (default: 100 = 1M samples)"
            echo "  --tulu-shards N      Number of shards for Tulu (default: 50 = 500K samples)"
            echo "  --tulu-v3-shards N   Number of shards for Tulu-v3.1-8b (default: 1000 = 10M samples)"
            echo "  --openhermes-shards N Number of shards for OpenHermes (default: 30 = 300K samples)"
            echo "  --slimpajama-shards N Number of shards for SlimPajama-6B (default: 1000 = 10M samples)"
            echo "  --fineweb-shards N   Number of shards for FineWeb EDU (default: 500 = 5M samples)"
            echo "  --tokenizer PATH     Path to tokenizer (default: ../qwen3_06b_base)"
            echo "  --data-dir PATH      Data directory (default: ./data)"
            echo "  --max-length N       Maximum sequence length (default: 10000)"
            echo "  --help               Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 --all                          # Download all datasets with default settings"
            echo "  $0 --pile --tulu                  # Download only Pile and Tulu"
            echo "  $0 --tulu --tulu-shards 100       # Download 1M samples from Tulu"
            echo "  $0 --openhermes --max-length 2048 # Download OpenHermes with 2048 max length"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# If --all is specified, download everything
if [ "$DOWNLOAD_ALL" = true ]; then
    DOWNLOAD_PILE=true
    DOWNLOAD_TULU=true
    DOWNLOAD_OPENHERMES=true
    DOWNLOAD_TULU_V3=true
    DOWNLOAD_SLIMPJAMA=true
    DOWNLOAD_FINEWEB=true
fi

# Check if at least one dataset is selected
if [ "$DOWNLOAD_PILE" = false ] && [ "$DOWNLOAD_TULU" = false ] && [ "$DOWNLOAD_OPENHERMES" = false ] && [ "$DOWNLOAD_TULU_V3" = false ] && [ "$DOWNLOAD_SLIMPJAMA" = false ] && [ "$DOWNLOAD_FINEWEB" = false ]; then
    print_warning "No datasets selected. Use --help for usage information."
    exit 1
fi

# Create data directory if it doesn't exist
mkdir -p ${DATA_DIR}

print_info "====================================="
print_info "Dataset Download Configuration"
print_info "====================================="
print_info "Tokenizer: ${TOKENIZER_PATH}"
print_info "Data directory: ${DATA_DIR}"
print_info "Max length: ${MAX_LENGTH}"
print_info "Num workers: ${NUM_PROC}"
print_info "====================================="
echo ""

# Download datasets
FAILED_DOWNLOADS=()

if [ "$DOWNLOAD_PILE" = true ]; then
    print_info "Downloading The Pile (${PILE_SHARDS} shards = $((PILE_SHARDS * 10000)) samples)"
    download_dataset "pile" "${DATA_DIR}/pile" ${PILE_SHARDS} "false" || FAILED_DOWNLOADS+=("pile")
    echo ""
fi

if [ "$DOWNLOAD_TULU" = true ]; then
    print_info "Downloading Tulu-v2 (${TULU_SHARDS} shards = $((TULU_SHARDS * 10000)) samples)"
    download_dataset "tulu-v2" "${DATA_DIR}/tulu" ${TULU_SHARDS} "true" || FAILED_DOWNLOADS+=("tulu-v2")
    echo ""
fi

if [ "$DOWNLOAD_OPENHERMES" = true ]; then
    print_info "Downloading OpenHermes-2.5 (${OPENHERMES_SHARDS} shards = $((OPENHERMES_SHARDS * 10000)) samples)"
    download_dataset "openhermes" "${DATA_DIR}/openhermes" ${OPENHERMES_SHARDS} "true" || FAILED_DOWNLOADS+=("openhermes")
    echo ""
fi

if [ "$DOWNLOAD_TULU_V3" = true ]; then
    print_info "Downloading Tulu-v3 (${TULU_V3_SHARDS} shards = $((TULU_V3_SHARDS * 10000)) samples)"
    # Note: Ensure "tulu-v3" is a valid name recognized by your download_and_tokenize.py script
    download_dataset "tulu-v3" "${DATA_DIR}/tulu-v3" ${TULU_V3_SHARDS} "true" || FAILED_DOWNLOADS+=("tulu-v3")
    echo ""
fi

if [ "$DOWNLOAD_SLIMPJAMA" = true ]; then
    print_info "Downloading SlimPajama-6B (${SLIMPJAMA_SHARDS} shards = $((SLIMPJAMA_SHARDS * 10000)) samples)"
    # Note: Ensure "slimpajama" is a valid name recognized by your download_and_tokenize.py script
    download_dataset "slimpajama" "${DATA_DIR}/slimpajama" ${SLIMPJAMA_SHARDS} "false" || FAILED_DOWNLOADS+=("slimpajama")
    echo ""
fi

if [ "$DOWNLOAD_FINEWEB" = true ]; then
    print_info "Downloading FineWeb EDU (${FINEWEB_SHARDS} shards = $((FINEWEB_SHARDS * 10000)) samples)"
    # Note: Ensure "fineweb-edu" is a valid name recognized by your download_and_tokenize.py script
    download_dataset "fineweb-edu" "${DATA_DIR}/fineweb" ${FINEWEB_SHARDS} "false" || FAILED_DOWNLOADS+=("fineweb-edu")
    echo ""
fi

# Summary
echo ""
print_info "====================================="
print_info "Download Summary"
print_info "====================================="

if [ ${#FAILED_DOWNLOADS[@]} -eq 0 ]; then
    print_success "All datasets downloaded successfully!"
    echo ""
    print_info "Dataset locations:"
    [ "$DOWNLOAD_PILE" = true ] && echo "  - Pile: ${DATA_DIR}/pile_train/ and ${DATA_DIR}/pile_val/"
    [ "$DOWNLOAD_TULU" = true ] && echo "  - Tulu-v2: ${DATA_DIR}/tulu_train/ and ${DATA_DIR}/tulu_val/"
    [ "$DOWNLOAD_OPENHERMES" = true ] && echo "  - OpenHermes: ${DATA_DIR}/openhermes_train/ and ${DATA_DIR}/openhermes_val/"
    [ "$DOWNLOAD_TULU_V3" = true ] && echo "  - Tulu-v3: ${DATA_DIR}/tulu-v3_train/ and ${DATA_DIR}/tulu-v3_val/"
    [ "$DOWNLOAD_SLIMPJAMA" = true ] && echo "  - SlimPajama-6B: ${DATA_DIR}/slimpajama_train/ and ${DATA_DIR}/slimpajama_val/"
    [ "$DOWNLOAD_FINEWEB" = true ] && echo "  - FineWeb EDU: ${DATA_DIR}/fineweb_train/ and ${DATA_DIR}/fineweb_val/"
    echo ""
    print_info "Next steps:"
    echo "  1. Update train_config.json to use these datasets"
    echo "  2. Set dataset_mixing_mode to 'mixed' for multi-dataset training"
    echo "  3. Configure datasets list with paths and weights"
    echo ""
    echo "Example config:"
    echo '  "data": {'
    echo '    "dataset_mixing_mode": "mixed",'
    echo '    "datasets": ['
    echo '      {"path": "data/tulu_train", "weight": 0.5, "type": "chat", "name": "tulu-v2"},'
    echo '      {"path": "data/openhermes_train", "weight": 0.5, "type": "chat", "name": "openhermes"}'
    echo '    ]'
    echo '  }'
else
    print_warning "Some datasets failed to download:"
    for dataset in "${FAILED_DOWNLOADS[@]}"; do
        echo "  - ${dataset}"
    done
    exit 1
fi
