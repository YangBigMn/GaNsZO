#MODEL=${MODEL:-facebook/opt-125m}
#MODEL=${MODEL:-facebook/opt-1.3b}
MODEL=${MODEL:-Qwen/Qwen3-4B}
#MODEL=${MODEL:-facebook/opt-6.7b}
#MODEL=${MODEL:-meta-llama/Meta-Llama-3.1-8B}
#MODEL=${MODEL:-facebook/opt-13b}
#MODEL=${MODEL:-facebook/opt-30b}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"

BS=${BS:-16}
LR=${LR:-1e-7}
EPS=${EPS:-1e-3}
SEED=${SEED:-0}
TRAIN=${TRAIN:-1024}
DEV=${DEV:-512}
EVAL=${EVAL:-1024}
STEPS=${STEPS:-20000}
EVAL_STEPS=${EVAL_STEPS:-20000}
WARMUP_STEP=${WARMUP_STEP:-0}
DECAY_STEP=${DECAY_STEP:-0}
ZO_LR_SCHEDULER_TYPE=${ZO_LR_SCHEDULER_TYPE:-'constant'}
WEIGHT_DECAY=${WEIGHT_DECAY:-0}
HESSIAN_SMOOTH_TYPE=${HESSIAN_SMOOTH_TYPE:-'constant1e-8'}
MAX_LENGTH=${MAX_LENGTH:-2048}
HIZOO_L=${HIZOO_L:-False}
SINGLE=${SINGLE:-False}
MODE=${MODE:-ft}
EXTRA_ARGS=""
if [ "$MODE" == "prefix" ]; then
    EXTRA_ARGS="--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act"
elif [ "$MODE" == "lora" ]; then
    EXTRA_ARGS="--lora"
fi
TAG=mezo-$MODE-$STEPS-$BS-$LR-$EPS-$SEED-$HESSIAN_SMOOTH_TYPE-$HIZOO_L-$SINGLE-hzo

TASK_ARGS=""
case $TASK in
    # For Copa, ReCoRD, SQuAD, DROP, we set --train_as_classification False; for others, set this flag to True
    WSC)
        TRAIN=448
        DEV=100
        ;;
    CB) # It has <1000 training examples. Only use 100 for dev
        TRAIN=144
        DEV=100
        ;;
    Copa) # It has <1000 training examples. Only use 100 for dev
        TRAIN=288
        DEV=100
        TASK_ARGS="--train_as_classification False"
        ;;
    ReCoRD) 
        TASK_ARGS="--train_as_classification False"
        ;;
    DROP)
        TASK_ARGS="--train_as_classification False"
        ;;
    SQuAD)
        TASK_ARGS="--train_as_classification False"
        ;;
    XSum)
        TRAIN=10000
        DEV=500
        EVAL=1000
        TASK_ARGS="--train_as_classification False"
        ;;
    Alpaca)
        TRAIN=10000
        DEV=500
        EVAL=1000
        TASK_ARGS="--train_as_classification False --max_new_tokens 128"
        ;;
esac

echo $TAG
echo "BS: $BS"
echo "LR: $LR"
echo "EPS: $EPS"
echo "SEED: $SEED"
echo "TRAIN/EVAL STEPS: $STEPS/$EVAL_STEPS"
echo "MODE: $MODE"
echo "Extra args: $EXTRA_ARGS $TASK_ARGS"

python run.py \
    --model_name $MODEL \
    --task_name $TASK \
    --output_dir ./ckpt/HiZOO/$TASK-${MODEL_NAME}-$TAG --tag $TAG --train_set_seed $SEED --num_train $TRAIN --num_dev $DEV --num_eval $EVAL --logging_steps 10 \
    --max_steps $STEPS \
    --trainer zo --load_float16 \
    --max_length $MAX_LENGTH \
    --hizoo_l $HIZOO_L \
    --single $SINGLE \
    --learning_rate $LR --zo_eps $EPS --per_device_train_batch_size $BS --lr_scheduler_type "constant" \
    --load_best_model_at_end --eval_strategy steps --save_strategy steps --save_total_limit 1 \
    --eval_steps $EVAL_STEPS --save_steps $EVAL_STEPS \
    --warmup_step $WARMUP_STEP --decay_step $DECAY_STEP  --zo_lr_scheduler_type $ZO_LR_SCHEDULER_TYPE \
    --weight_decay $WEIGHT_DECAY --hessian_smooth_type $HESSIAN_SMOOTH_TYPE \
    --train_as_classification \
    $EXTRA_ARGS \
    $TASK_ARGS \
    "$@"
