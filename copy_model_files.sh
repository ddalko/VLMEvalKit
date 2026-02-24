#!/bin/bash

# InternVL 모델 checkpoint에 필요한 파일들을 복사하는 스크립트
# Usage: ./copy_model_files.sh <checkpoint_path>

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# checkpoint 경로 입력 확인
if [ -z "$1" ]; then
    echo -e "${RED}Error: checkpoint 경로를 입력해주세요.${NC}"
    echo "Usage: $0 <checkpoint_path>"
    echo "Example: $0 /fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/work_dirs/260127_r1_bi/%j/checkpoint-1000"
    exit 1
fi

CHECKPOINT_PATH="$1"

# %j 패턴이 있는 경우 경고
if [[ "$CHECKPOINT_PATH" == *"%j"* ]]; then
    echo -e "${YELLOW}Warning: 경로에 '%j'가 포함되어 있습니다.${NC}"
    echo -e "${YELLOW}SLURM job ID 패턴으로 보입니다. 실제 경로로 변경해주세요.${NC}"
    
    # 가능한 디렉토리 찾기
    BASE_DIR="${CHECKPOINT_PATH/\/%j*/}"
    if [ -d "$BASE_DIR" ]; then
        echo -e "\n${YELLOW}가능한 디렉토리 목록:${NC}"
        find "$BASE_DIR" -maxdepth 1 -type d -name "[0-9]*" 2>/dev/null | sort
    fi
    exit 1
fi

# checkpoint 디렉토리 존재 확인
if [ ! -d "$CHECKPOINT_PATH" ]; then
    echo -e "${RED}Error: checkpoint 디렉토리가 존재하지 않습니다: $CHECKPOINT_PATH${NC}"
    exit 1
fi

# 소스 파일 경로
SOURCE_DIR="/fsx/VLM/internvl3_5/code/InternVL-debug/internvl_chat_gpt_oss/internvl/model/internvl_chat"

# 소스 디렉토리 존재 확인
if [ ! -d "$SOURCE_DIR" ]; then
    echo -e "${RED}Error: 소스 디렉토리가 존재하지 않습니다: $SOURCE_DIR${NC}"
    exit 1
fi

echo -e "${GREEN}Checkpoint 경로: $CHECKPOINT_PATH${NC}"
echo -e "${GREEN}소스 경로: $SOURCE_DIR${NC}"
echo ""

# 복사할 파일 목록
FILES=(
    "__init__.py"
    "configuration_intern_vit.py"
    "configuration_internvl_chat.py"
    "conversation.py"
    "modeling_intern_vit.py"
    "modeling_internvl_chat.py"
)

# 이미 존재하는 파일 확인
existing_files=0
for file in "${FILES[@]}"; do
    if [ -f "$CHECKPOINT_PATH/$file" ]; then
        ((existing_files++))
    fi
done

if [ $existing_files -gt 0 ]; then
    echo -e "${YELLOW}Warning: $existing_files개의 파일이 이미 존재합니다.${NC}"
    read -p "덮어쓰시겠습니까? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${YELLOW}작업을 취소했습니다.${NC}"
        exit 0
    fi
fi

# 파일 복사
echo -e "${GREEN}파일 복사 시작...${NC}"
copied_count=0
failed_count=0

for file in "${FILES[@]}"; do
    if [ -f "$SOURCE_DIR/$file" ]; then
        cp "$SOURCE_DIR/$file" "$CHECKPOINT_PATH/"
        if [ $? -eq 0 ]; then
            echo -e "  ${GREEN}✓${NC} $file"
            ((copied_count++))
        else
            echo -e "  ${RED}✗${NC} $file (복사 실패)"
            ((failed_count++))
        fi
    else
        echo -e "  ${YELLOW}⚠${NC} $file (소스 파일 없음)"
        ((failed_count++))
    fi
done

echo ""
echo -e "${GREEN}복사 완료: $copied_count개 파일${NC}"
if [ $failed_count -gt 0 ]; then
    echo -e "${RED}실패: $failed_count개 파일${NC}"
fi

# 결과 확인
echo ""
echo -e "${GREEN}복사된 파일 목록:${NC}"
ls -lh "$CHECKPOINT_PATH"/*.py 2>/dev/null | grep -E "(configuration_internvl_chat|modeling_internvl_chat|configuration_intern_vit|modeling_intern_vit|__init__|conversation)\.py$" | awk '{print "  " $9}' | xargs -n 1 basename

echo ""
echo -e "${GREEN}✓ 작업이 완료되었습니다!${NC}"
